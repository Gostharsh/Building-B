def compute_metrics(pred, mask, num_classes=2):
    from sklearn.metrics import confusion_matrix
    import numpy as np

    pred = pred.flatten()
    mask = mask.flatten()
    cm = confusion_matrix(mask, pred, labels=list(range(num_classes)))

    ious = []
    dices = []
    for i in range(num_classes):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        union = TP + FP + FN
        iou = TP / union if union != 0 else 0
        dice = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0
        ious.append(iou)
        dices.append(dice)

    return ious, dices
