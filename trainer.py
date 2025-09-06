from __future__ import annotations
import json
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from keras import callbacks


from config import ARTIFACTS_DIR, DATASET_DIR, SEED
from features import (
list_wav_files_by_genre, split_by_files, extract_dataset,
build_label_maps, compute_norm_stats, apply_norm
)
from model_cnn import build_cnn

def train_cnn(save_prefix: str = "cnn_mels") -> None:
    items = list_wav_files_by_genre(DATASET_DIR)
    genre2id, id2genre = build_label_maps(items)
    num_classes = len(genre2id)


    train_files, val_files, test_files = split_by_files(items, test_size=0.15, val_size=0.15, seed=SEED)


    X_train, y_train = extract_dataset(train_files, genre2id)
    X_val, y_val = extract_dataset(val_files, genre2id)
    X_test, y_test = extract_dataset(test_files, genre2id)


    mean, std = compute_norm_stats(X_train)
    X_train = apply_norm(X_train, mean, std)
    X_val = apply_norm(X_val, mean, std)
    X_test = apply_norm(X_test, mean, std)


    with open(ARTIFACTS_DIR/"norm.json", "w") as f:
        json.dump({"mean":mean, "std":std}, f, indent=2)
    with open(ARTIFACTS_DIR/"label_maps.json", "w") as f:
        json.dump({"genre2id": genre2id, "id2genre": {str(k):v for k,v in id2genre.items()}}, f, indent=2)


    class_weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(class_weights)}


    model = build_cnn(input_shape=X_train.shape[1:], num_classes=num_classes)


    cbs = [
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
    callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
    callbacks.ModelCheckpoint(ARTIFACTS_DIR/f"best_{save_prefix}.keras", monitor="val_loss", save_best_only=True, verbose=1),
    ]


    model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=64,
    class_weight=class_weights,
    callbacks=cbs,
    verbose=1,
    )


    # segment-level eval
    y_pred_seg = model.predict(X_test, verbose=0).argmax(axis=1)
    print("SEG macro-F1:", f1_score(y_test, y_pred_seg, average="macro"))
    print(classification_report(y_test, y_pred_seg, target_names=[id2genre[i] for i in range(num_classes)]))


    # confusion matrix (segments)
    cm = confusion_matrix(y_test, y_pred_seg, labels=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(num_classes), yticks=np.arange(num_classes),
        xticklabels=[id2genre[i] for i in range(num_classes)],
        yticklabels=[id2genre[i] for i in range(num_classes)],
        ylabel='True', xlabel='Pred (segments)')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR/f"cm_segments_{save_prefix}.png", dpi=150)
    plt.close(fig)


    # save final
    model.save(ARTIFACTS_DIR/f"final_{save_prefix}.keras")