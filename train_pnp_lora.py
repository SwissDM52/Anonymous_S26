from torchvision.models import resnet18
import torchvision
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from peft import LoraConfig, PeftMixedModel

import os
import json
import copy
import random
import math
import argparse

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import Image


class ResNet18Backbone(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.resnet = resnet18(weights=None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)



from tiny10_split import load_split


def load_backbone(path: str, num_classes: int = 10) -> nn.Module:
    """
        Compatible with two saving methods:
          1) torch.save(model) -> directly load to get nn.Module
          2) torch.save(model.state_dict()) -> load to get dict, need to re-instantiate then load_state_dict
    """
    obj = torch.load(path, map_location=device)
    if isinstance(obj, nn.Module):
        model = obj
    elif isinstance(obj, dict):
        model = ResNet18Backbone(num_classes=num_classes)
        missing, unexpected = model.load_state_dict(obj, strict=False)
        if missing:
            print("[load_backbone] missing keys:", missing[:10], "..." if len(missing) > 10 else "")
        if unexpected:
            print("[load_backbone] unexpected keys:", unexpected[:10], "..." if len(unexpected) > 10 else "")
    else:
        raise TypeError(f"Unknown checkpoint type: {type(obj)}")
    return model.to(device)

def validate(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in dataloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f'Accuracy: {acc:.2f}%')
    return acc

def kl_to_uniform(logits, num_classes: int):
    p = F.log_softmax(logits, dim=1)
    p_prob = p.exp()
    return (p_prob * p).sum(dim=1).mean() + math.log(num_classes)

transform_test = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]),    ])

def resnet_feature_activation_loss(model, x):
    m = model.resnet if hasattr(model, "resnet") else model

    h = m.conv1(x)
    h = m.bn1(h)
    h = m.relu(h)
    h = m.maxpool(h)

    h = m.layer1(h)
    h = m.layer2(h)
    h = m.layer3(h)
    h = m.layer4(h)

    h = m.avgpool(h)
    h = torch.flatten(h, 1)

    return (h ** 2).mean()

def calculate_lora_orthogonality_loss(model, mode="abs_cosine"):
    """
    Orthogonality options operate on effective LoRA updates (Delta W = B @ A).

    abs_cosine: exactly the original implementation
    squared_cosine: squared cosine similarity
    squared_inner: squared Frobenius inner product
    none: disable orthogonality regularization
    """
    target_device = next(model.parameters()).device

    if mode == "none":
        return torch.zeros((), device=target_device)

    if mode not in ("abs_cosine", "squared_cosine", "squared_inner"):
        raise ValueError(f"Unsupported orthogonality mode: {mode}")

    # Keep the original implementation unchanged for the default mode.
    if mode == "abs_cosine":
        ortho_loss = 0.0
        count = 0

        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "adapter_S" in module.lora_A and "adapter_B" in module.lora_A:
                AS = module.lora_A["adapter_S"].weight  # [r, in_features]
                BS = module.lora_B["adapter_S"].weight  # [out_features, r]

                AB = module.lora_A["adapter_B"].weight
                BB = module.lora_B["adapter_B"].weight

                WS = BS.view(BS.size(0), -1) @ AS.view(AS.size(0), -1)
                WB = BB.view(BB.size(0), -1) @ AB.view(AB.size(0), -1)

                mag_S = torch.norm(WS, p='fro')
                mag_B = torch.norm(WB, p='fro')

                if mag_S > 1e-6 and mag_B > 1e-6:
                    inner_product = torch.sum(WS * WB)
                    ortho_loss += torch.abs(inner_product) / (mag_S * mag_B)
                    count += 1

        return ortho_loss / count if count > 0 else torch.tensor(0.0).to(target_device)

    layer_losses = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "adapter_S" in module.lora_A and "adapter_B" in module.lora_A:
            AS = module.lora_A["adapter_S"].weight
            BS = module.lora_B["adapter_S"].weight
            AB = module.lora_A["adapter_B"].weight
            BB = module.lora_B["adapter_B"].weight

            WS = BS.view(BS.size(0), -1) @ AS.view(AS.size(0), -1)
            WB = BB.view(BB.size(0), -1) @ AB.view(AB.size(0), -1)

            mag_S = torch.norm(WS, p='fro')
            mag_B = torch.norm(WB, p='fro')

            if mag_S > 1e-6 and mag_B > 1e-6:
                inner_product = torch.sum(WS * WB)
                if mode == "squared_cosine":
                    cosine = inner_product / (mag_S * mag_B)
                    layer_loss = cosine.square()
                else:  # mode == "squared_inner"
                    layer_loss = inner_product.square()
                layer_losses.append(layer_loss)

    return torch.stack(layer_losses).mean() if layer_losses else torch.tensor(0.0).to(target_device)


def random_incorrect_labels(labels, num_classes):
    """Sample uniformly from all class labels except each example's true label."""
    offsets = torch.randint(
        low=1, high=num_classes, size=labels.shape, device=labels.device
    )
    return (labels + offsets) % num_classes


def compute_suppressor_loss(
    logits, images, labels, model, mode="kl_act",
    lambda_act=0.015, num_classes=10
):
    """
    S-loss options:
      kl: KL(prediction || uniform)
      random_ce: CE with randomly sampled incorrect labels
      kl_act: KL-to-Uniform + activation shrinkage (current default)
      random_ce_act: random-incorrect-label CE + activation shrinkage
      act: activation shrinkage only
    """
    zero = logits.new_zeros(())
    supervision_loss = zero
    activation_loss = zero

    if mode in ("kl", "kl_act"):
        supervision_loss = kl_to_uniform(logits, num_classes)
    elif mode in ("random_ce", "random_ce_act"):
        random_labels = random_incorrect_labels(labels, num_classes)
        supervision_loss = F.cross_entropy(logits, random_labels)

    if mode in ("kl_act", "random_ce_act", "act"):
        activation_loss = resnet_feature_activation_loss(model, images)

    if mode in ("kl", "random_ce"):
        total_loss = supervision_loss
    elif mode in ("kl_act", "random_ce_act"):
        total_loss = supervision_loss + lambda_act * activation_loss
    elif mode == "act":
        total_loss = lambda_act * activation_loss
    else:
        raise ValueError(f"Unsupported S-loss mode: {mode}")

    return total_loss, supervision_loss, activation_loss


def print_update_status(model, target_adapter):
    print(f"\n>>> Switching to stage: training {target_adapter} <<<")

    active_params = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"    [Status] Updating parameter prefix: {set([n.split('.')[-1] for n in active_params])}")
    print(f"    [Status] Total number of trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")


def print_trainable_parameters_MB(model):
    trainable_params = 0
    trainable_bytes = 0
    all_params = 0
    all_bytes = 0
    for _, p in model.named_parameters():
        n = p.numel()
        s = n * p.element_size()
        all_params += n
        all_bytes += s
        if p.requires_grad:
            trainable_params += n
            trainable_bytes += s
    trainable_mb = trainable_bytes / (1024 ** 2)
    all_mb = all_bytes / (1024 ** 2)
    trainable_pct = 100.0 * trainable_params / all_params if all_params > 0 else 0
    print(
        f"trainable params: {trainable_mb:.4f} MB "
        f"|| all params: {all_mb:.4f} MB "
        f"|| trainable%: {trainable_pct:.4f}"
    )


def forward_manual_joint(model, x, mode="S+B", verbose=False):
    with model.disable_adapter():
        base_logits = model(x)

    model.set_adapter("adapter_S")
    yS = model(x)
    delta_s = yS - base_logits

    model.set_adapter("adapter_B")
    yB = model(x)
    delta_b = yB - base_logits

    if verbose:
        strength_s = torch.norm(delta_s).item()
        strength_b = torch.norm(delta_b).item()
        print(f"[forward] mode: {mode} | S strength: {strength_s:.4f} | B strength: {strength_b:.4f}")

    if mode == "S+B":
        return base_logits + delta_s + delta_b
    elif mode == "B-S":
        return base_logits - delta_s + delta_b
    elif mode == "S":
        return yS
    elif mode == "B":
        return yB


    return base_logits

def evaluate_plain(model, loader):
    # Evaluate without gradients and restore each module's previous mode.
    training_states = {module: module.training for module in model.modules()}
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    for module, was_training in training_states.items():
        module.training = was_training

    return correct / total


def prepare_alternating_training(model, train_target):
    """
    Alternating optimization with both LoRA modules active in every forward pass.

    - Both stages use Backbone + S + B for forward computation.
    - The Suppressor stage updates only adapter_S.
    - The Booster stage updates only adapter_B.
    """
    if train_target not in ("adapter_S", "adapter_B"):
        raise ValueError(
            f"Unsupported train_target={train_target!r}; "
            "expected 'adapter_S' or 'adapter_B'."
        )

    # Do not call set_adapter() here: both S and B must remain active
    # in the forward pass throughout alternating optimization.
    for name, param in model.named_parameters():
        if "lora_" in name and train_target in name:
            param.requires_grad = True
        else:
            # Freeze the backbone and the other LoRA module for this stage.
            param.requires_grad = False


def load_resnet18_backbone(path: str, num_classes: int = 10) -> nn.Module:
    backbone = resnet18(weights=None)
    backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    checkpoint = torch.load(path, map_location=device)
    backbone.load_state_dict(checkpoint['model_state_dict'])
    backbone.eval()
    return backbone

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PnP-NFTL with selectable Suppressor and orthogonality losses."
    )
    parser.add_argument(
        "--s-loss-mode",
        choices=["kl", "random_ce", "kl_act", "random_ce_act", "act"],
        default="kl_act",
        help="Suppressor loss: kl, random_ce, kl_act, random_ce_act, or act.",
    )
    parser.add_argument(
        "--orth-mode",
        choices=["abs_cosine", "squared_cosine", "squared_inner", "none"],
        default="abs_cosine",
        help="Orthogonality loss: abs cosine, squared cosine, squared inner product, or none.",
    )
    parser.add_argument("--lambda-act", type=float, default=0.025)
    parser.add_argument("--lambda-orth", type=float, default=0.5)
    parser.add_argument("--lr-s", type=float, default=1.2e-4,
                        help="learning rate of the S adapter (default equals the original hard-coded value)")
    parser.add_argument("--lr-b", type=float, default=2e-5,
                        help="learning rate of the B adapter (default equals the original hard-coded value)")
    parser.add_argument("--max-b-epochs", type=int, default=20,
                        help="Maximum B passes per outer epoch; 0 means unlimited.")
    parser.add_argument("--max-drop-pp", type=float, default=2.0,
                        help="Allowed CIFAR-10 accuracy drop in percentage points (strictly below this value).")
    args = parser.parse_args()
    if not math.isfinite(args.max_drop_pp) or not 0 <= args.max_drop_pp <= 100:
        parser.error("--max-drop-pp must be between 0 and 100")
    if args.max_b_epochs < 0:
        parser.error("--max-b-epochs must be nonnegative")
    return args


def main():
        args = parse_args()
        print("Loading pretrained backbone...")
        base_model = load_resnet18_backbone(
            "./checkpoints/resnet18_cifar10_best.pth", num_classes=10
        )
        base_model.to(device)

        benign_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
        benign_testloader = torch.utils.data.DataLoader(benign_testset, batch_size=128, shuffle=False, num_workers=2)

        full_trainset_cifar = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_test
        )
        # Keep the original validation indices, but include them in B fine-tuning.
        _, valset_cifar = torch.utils.data.random_split(
            full_trainset_cifar, [45000, 5000],
            generator=torch.Generator().manual_seed(42)
        )
        trainloader_cifar = DataLoader(
            full_trainset_cifar, batch_size=64, shuffle=True, num_workers=0
        )
        benign_valloader = DataLoader(
            valset_cifar, batch_size=128, shuffle=False, num_workers=2
        )
        print("CIFAR-10: B train=50000, validation=5000 (subset of B train, seed=42), test=10000")

        # Measure the original backbone on the validation set.
        # Preserve RNG state so this extra evaluation does not change training.
        rng_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices):
            original_acc = evaluate_plain(base_model, benign_valloader)
        print(f"Original CIFAR-10 Val Acc: {original_acc * 100:.2f}%")
        max_drop_pp = args.max_drop_pp

        suppression_ds = load_split("protect", transform_test)
        suppression_loader = DataLoader(suppression_ds, batch_size=64, shuffle=True)

        config_S = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["conv1", "conv2", "fc", "downsample.0"],
            lora_dropout=0,
            bias="none",
        )

        lora_model = PeftMixedModel(base_model, config_S, adapter_name="adapter_S")

        config_B = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["conv1", "conv2", "fc", "downsample.0"],
            lora_dropout=0,
            bias="none"
        )
        lora_model.add_adapter("adapter_B", config_B)

        lora_model.base_model.set_adapter(["adapter_S", "adapter_B"])

        criterion = nn.CrossEntropyLoss()
        params_S = [p for n, p in lora_model.named_parameters() if "adapter_S" in n]
        params_B = [p for n, p in lora_model.named_parameters() if "adapter_B" in n]

        lr_S = args.lr_s

        optimizer_S = torch.optim.Adam(params_S, lr=lr_S)

        optimizer_B = torch.optim.Adam(params_B, lr=args.lr_b)


        epochs = 20
        for epoch in range(epochs):
            prepare_alternating_training(lora_model, "adapter_S")

            epoch_loss_s = 0.0
            num_batches_s = 0
            epoch_loss_s_supervision = 0.0
            epoch_loss_s_activation = 0.0
            for imgs, labels in suppression_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                optimizer_S.zero_grad()
                logits = lora_model(imgs)
                loss, loss_s_supervision, loss_s_activation = compute_suppressor_loss(
                    logits=logits,
                    images=imgs,
                    labels=labels,
                    model=lora_model,
                    mode=args.s_loss_mode,
                    lambda_act=args.lambda_act,
                    num_classes=10,
                )
                loss.backward()
                optimizer_S.step()
                epoch_loss_s += loss.item()
                epoch_loss_s_supervision += loss_s_supervision.item()
                epoch_loss_s_activation += loss_s_activation.item()
                num_batches_s += 1

            avg_loss_s = epoch_loss_s / num_batches_s if num_batches_s > 0 else 0.0

            prepare_alternating_training(lora_model, "adapter_B")

            epoch_loss_c = 0.0
            epoch_loss_orth = 0.0
            epoch_loss_b = 0.0
            num_batches_b = 0
            b_rounds = 0
            while True:
                for imgs, labels in trainloader_cifar:
                    optimizer_B.zero_grad()
                    logits = lora_model(imgs.to(device))
                    loss_c = criterion(logits, labels.to(device))
                    loss_orth = calculate_lora_orthogonality_loss(
                        lora_model, mode=args.orth_mode
                    )
                    lossB = loss_c + args.lambda_orth * loss_orth
                    lossB.backward()
                    optimizer_B.step()
                    epoch_loss_c += loss_c.item()
                    epoch_loss_orth += loss_orth.item() if isinstance(loss_orth, torch.Tensor) else loss_orth
                    epoch_loss_b += lossB.item()
                    num_batches_b += 1
                b_rounds += 1
                cifar10_acc = evaluate_plain(lora_model, benign_valloader)
                acc_drop_pp = (original_acc - cifar10_acc) * 100
                eligible = acc_drop_pp < max_drop_pp - 1e-9
                if eligible:
                    break
                if args.max_b_epochs and b_rounds >= args.max_b_epochs:
                    break
                print(f"Epoch {epoch + 1:02d}/{epochs} | B pass {b_rounds} | "
                      f"CIFAR-10 Val Acc: {cifar10_acc * 100:.2f}% | "
                      f"Drop: {acc_drop_pp:.2f} pp | Repeat B", flush=True)

            avg_s_supervision = (
                epoch_loss_s_supervision / num_batches_s if num_batches_s > 0 else 0.0
            )
            avg_s_activation = (
                epoch_loss_s_activation / num_batches_s if num_batches_s > 0 else 0.0
            )
            avg_loss_c = epoch_loss_c / num_batches_b if num_batches_b > 0 else 0.0
            avg_loss_orth = epoch_loss_orth / num_batches_b if num_batches_b > 0 else 0.0
            avg_loss_b = epoch_loss_b / num_batches_b if num_batches_b > 0 else 0.0

            total_loss = avg_loss_s + avg_loss_b
            acc_drop_pp = (original_acc - cifar10_acc) * 100
            # Strictly less than the configured drop in percentage points.
            eligible = acc_drop_pp < max_drop_pp - 1e-9
            print(
                f"Epoch {epoch + 1:02d}/{epochs} | B passes: {b_rounds} | "
                f"CIFAR-10 Val Acc: {cifar10_acc * 100:.2f}% | "
                f"Drop: {acc_drop_pp:.2f} pp | "
                f"Total Loss: {total_loss:.4f} "
                f"(S: {avg_loss_s:.4f}, B: {avg_loss_b:.4f}) | "
                f"S Loss: {avg_loss_s:.4f} "
                f"(Sup: {avg_s_supervision:.4f}, Act: {avg_s_activation:.4f}) | "
                f"B Loss: {avg_loss_b:.4f} "
                f"(CE: {avg_loss_c:.4f}, Orth: {avg_loss_orth:.4f})"
            )

            with open("metrics.jsonl", "a") as _f:
                _f.write(json.dumps({
                    "epoch": epoch + 1,
                    "cifar_val_acc": round(cifar10_acc * 100, 4),
                    "drop_pp": round(acc_drop_pp, 4),
                    "eligible": bool(eligible),
                    "b_passes": b_rounds,
                }) + "\n")

            if not eligible:
                print(f"Stopped at epoch {epoch + 1}: B did not recover within "
                      f"{b_rounds} passes. No further S update.", flush=True)
                break


        lora_model.eval()

        is_default_config = (
            args.s_loss_mode == "kl_act"
            and args.orth_mode == "abs_cosine"
            and abs(args.lambda_act - 0.015) < 1e-12
            and abs(args.lambda_orth - 0.5) < 1e-12
        )
        run_suffix = (
            "" if is_default_config else
            f"_{args.s_loss_mode}_{args.orth_mode}"
            f"_la{args.lambda_act:g}_lo{args.lambda_orth:g}"
        )

        lora_model.base_model.set_adapter(["adapter_S"])

        model_S_only = copy.deepcopy(lora_model).base_model.merge_and_unload()


        s_only_acc = evaluate_plain(model_S_only, benign_testloader)

        lora_model.base_model.set_adapter(["adapter_S", "adapter_B"])
        model_final = lora_model.base_model.merge_and_unload()

        s_B_acc = evaluate_plain(model_final, benign_testloader)

        s_B_acc_t = evaluate_plain(model_final, suppression_loader)

        print(
            f"Final CIFAR-10 Test Accuracy | S only: {s_only_acc * 100:.2f}% "
            f"| S+B: {s_B_acc * 100:.2f}%"
        )


        torch.save(
            model_final.cpu(),
            f"backbone_with_lora_SB_merged_resnet{run_suffix}.pth"
        )

if __name__ == "__main__":
    main()