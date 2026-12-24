"""One real RF-DETR segmentation loss / gradient update on prepared COCO, without weights download."""

import argparse, json
from pathlib import Path
import torch
from torchvision.transforms.functional import to_tensor, normalize
from torchvision.ops import box_convert
from rfdetr import RFDETRSeg2XLarge
from rfdetr.datasets.coco import CocoDetection
from rfdetr.models.lwdetr import build_criterion_from_config


def run(root, device):
    torch.manual_seed(721)
    torch.set_num_threads(3)
    train = root / "train"
    ds = CocoDetection(
        train,
        train / "_annotations.coco.json",
        None,
        include_masks=True,
        remap_category_ids=True,
    )
    im, t = ds[0]
    w, h = im.size
    x = normalize(to_tensor(im), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).to(
        device
    )
    t = {k: v.to(device) for k, v in t.items() if isinstance(v, torch.Tensor)}
    t["boxes"] = box_convert(t["boxes"], "xyxy", "cxcywh") / torch.tensor(
        [w, h, w, h], device=device
    )
    detector = RFDETRSeg2XLarge(
        device=device,
        pretrain_weights=None,
        num_classes=len(ds.coco.cats),
        group_detr=1,
    )
    net = detector.model.model
    # Validate the real mask, box and class losses with a small memory footprint.
    # GPU training uses pretrained weights, all layers, and the original query groups.
    for n, p in net.named_parameters():
        p.requires_grad_(
            n.startswith(("class_embed.", "segmentation_head.", "bbox_embed."))
        )
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=1e-5)
    criterion, _ = build_criterion_from_config(
        detector.model_config, detector.get_train_config(dataset_dir=str(root))
    )
    net.train()
    criterion.to(device)
    prediction = net([x], [t])
    loss = criterion(prediction, [t])
    val = sum(
        v * criterion.weight_dict[k]
        for k, v in loss.items()
        if k in criterion.weight_dict
    )
    opt.zero_grad()
    val.backward()
    grad = sum(
        p.grad.detach().abs().sum().item()
        for p in net.parameters()
        if p.grad is not None
    )
    if not torch.isfinite(val) or not 0 < grad < float("inf"):
        raise ValueError("invalid gradient")
    opt.step()
    print(
        json.dumps(
            dict(
                input=[w, h],
                instances=len(t["labels"]),
                loss=val.item(),
                gradient_L1=grad,
                optimizer_steps=1,
                keys=[
                    k
                    for k in loss
                    if k in criterion.weight_dict and not k[-1].isdigit()
                ],
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    run(a.root, a.device)
