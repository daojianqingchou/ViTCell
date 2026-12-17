# /// script
# dependencies = [
#   "accelerate",
#   "vit-pytorch",
#   "wandb"
# ]
# ///



from pathlib import Path
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from PIL import Image
import torchvision.transforms as T
from torchvision.datasets import CIFAR100
import argparse
import random
from copy import copy
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ================可视化相关设置 ================
SAVE_PLOTS = True  # 是否保存图表


# constants
# 每批次处理的图片个数
BATCH_SIZE = 64
# 学习速度，0.0001
LEARNING_RATE = 1e-4
# 学习轮次 次数
EPOCHS = 200
#  # 辅助损失的权重，0.1

TRACK_EXPERIMENT_ONLINE = False



# ================================================================
# 【模式切换】3 类模式 / 9 类模式
#   当前使用: 3 类模式（按三大细胞类型：BT549 / MB231 / MCF10A，忽略流速）
#   如需切回 9 类模式（大类+流速，如 BT549_0.6ml）：
#     1. 复制 cells_class_9.json → cells_class.json
#     2. 取消注释下方 === 9类映射 === 的 CLASS_FOLDER_MAP
#     3. 注释掉下方 === 3类映射 === 的 CLASS_FOLDER_MAP_3CLASS
#     4. 注释掉下方 3 类 CellDataset，取消注释 9 类 CellDataset
# ================================================================

# ==================== 9类映射（大类+流速，注释备用） ====================
# CLASS_FOLDER_MAP = {
#     "BT549_0.6ml": "bt549/0.6ml",
#     "BT549_0.9ml": "bt549/0.9ml",
#     "BT549_1.2ml": "bt549/1.2ml",
#     "MB231_0.6ml": "MB231/MB231 0.6ml",
#     "MB231_0.9ml": "MB231/MB231 0.9ml",
#     "MB231_1.2ml": "MB231/MB231 1.2ml",
#     "MCF10A_0.6ml": "MCF10A/MCF10A 0.6ml",
#     "MCF10A_0.9ml": "MCF10A/MCF10A 0.9ml",
#     "MCF10A_1.2ml": "MCF10A/MCF10A 1.2ml",
# }

# ==================== 3类映射（当前活跃） ====================
# 每个大类对应多个流速子文件夹，全部收集
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "All_Cells_Set"
RESULTS_DIR = PROJECT_DIR / "all_cells_results"

CLASS_FOLDER_MAP_3CLASS = {
    "BT549": ["BT549-Cells"],
    "MB231": ["MB231-Cells"],
    "MCF10A": ["MCF10A-Cells"],
}

# ====================================================================
# 【当前活跃】3 类 CellDataset
# ====================================================================
class CellDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}

        # 加载类别标签（当前 cells_class_3.json 为 3 类）
        with open(PROJECT_DIR / 'cells_class_3.json', 'r', encoding='utf-8') as f:
            self.class_names = json.load(f)

        # 建立类别到索引的映射
        for class_idx, class_name in enumerate(self.class_names):
            self.class_to_idx[class_name] = class_idx

        # 收集所有图片：每个大类下遍历所有流速子文件夹
        for class_idx, class_name in enumerate(self.class_names):
            sub_folders = CLASS_FOLDER_MAP_3CLASS.get(class_name, [class_name])
            for sub_folder in sub_folders:
                class_dir = os.path.join(image_dir, sub_folder)
                if os.path.exists(class_dir):
                    for img_file in sorted(os.listdir(class_dir)):
                        if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                            self.samples.append((
                                os.path.join(class_dir, img_file),
                                class_idx
                            ))

        missing = set(self.class_to_idx.values()) - {label for _, label in self.samples}
        if missing:
            raise ValueError(f"Missing images under {image_dir}: {[self.class_names[i] for i in sorted(missing)]}")

        print(f"加载细胞数据: {len(self.samples)} 张图片, {len(self.class_names)} 个类别")
        if len(self.samples) == 0:
            raise ValueError(f"在目录 {image_dir} 中没有找到任何图片文件")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # 获取第idx张图片和它的标签
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB') # 打开图片并转为RGB格式
            if self.transform:
                image = self.transform(image) # 对图片进行变换处理
            return image, label
        except Exception as e:
            print(f"加载图片失败: {img_path}, 错误: {e}")
            raise

# ====================================================================
# 【9 类 CellDataset — 注释备用】取消注释下方代码并注释上方 3 类版本
# ====================================================================
# class CellDataset(Dataset):
#     def __init__(self, image_dir, transform=None):
#         self.image_dir = image_dir
#         self.transform = transform
#         self.samples = []
#         self.class_to_idx = {}
#
#         # 加载类别标签（需将 cells_class_9.json 复制为 cells_class.json）
#         with open('cells_class.json', 'r', encoding='utf-8') as f:
#             self.class_names = json.load(f)
#
#         for class_idx, class_name in enumerate(self.class_names):
#             self.class_to_idx[class_name] = class_idx
#
#         for class_idx, class_name in enumerate(self.class_names):
#             relative_path = CLASS_FOLDER_MAP.get(class_name, class_name)
#             class_dir = os.path.join(image_dir, relative_path)
#             if os.path.exists(class_dir):
#                 for img_file in os.listdir(class_dir):
#                     if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
#                         self.samples.append((
#                             os.path.join(class_dir, img_file),
#                             class_idx
#                         ))
#
#         print(f"加载细胞数据: {len(self.samples)} 张图片, {len(self.class_names)} 个类别")
#         if len(self.samples) == 0:
#             raise ValueError(f"在目录 {image_dir} 中没有找到任何图片文件")
#
#     def __len__(self):
#         return len(self.samples)
#
#     def __getitem__(self, idx):
#         img_path, label = self.samples[idx]
#         try:
#             image = Image.open(img_path).convert('RGB')
#             if self.transform:
#                 image = self.transform(image)
#             return image, label
#         except Exception as e:
#             print(f"加载图片失败: {img_path}, 错误: {e}")
#             return torch.zeros(3, 224, 224), 0





# helpers
def exists(v):
    return v is not None



# ================ 绘制类别准确率曲线的函数 ================
def plot_class_accuracy_curves(epochs, overall_accuracies, class_accuracies_dict, class_names,
                               best_epoch, best_accuracy, save_path='class_accuracy_curves.png',
                               test_recall=None):
    """
    绘制每个类别的准确率随epoch变化的曲线
    """
    layout = (1, 3) if test_recall is None else (2, 2)
    plt.figure(figsize=(16, 4.8) if test_recall is None else (14, 9))

    # 子图1: 总体准确率曲线
    plt.subplot(*layout, 1)
    plt.plot(epochs, overall_accuracies, 'b-', linewidth=2, label='Overall Accuracy')
    plt.xlabel('Training Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    plt.title('Overall Validation Accuracy by Epoch', fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11)
    plt.ylim([0, 1.05])

    # 标记最佳准确率
    if best_epoch > 0 and best_accuracy > 0:
        plt.scatter(best_epoch, best_accuracy, color='red', s=150, zorder=5)
        plt.annotate(f'Best: {best_accuracy:.2%}\nEpoch: {best_epoch}',
                     xy=(best_epoch, best_accuracy),
                     xytext=(best_epoch + 0.05 * max(epochs), best_accuracy - 0.1),
                     arrowprops=dict(arrowstyle='->', color='red'))

    # 子图2: 每个类别的准确率曲线
    plt.subplot(*layout, 2)
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']
    for idx, class_name in enumerate(class_names):
        if class_name in class_accuracies_dict and class_accuracies_dict[class_name]:
            acc_list = class_accuracies_dict[class_name]
            color = colors[idx % len(colors)]
            plt.plot(epochs, acc_list, '-', color=color, linewidth=2, label=class_name)

    plt.xlabel('Training Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    plt.title('Class-wise Validation Accuracy by Epoch', fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=10, loc='best')
    plt.ylim([0, 1.05])

    # 子图3: 准确率变化率
    plt.subplot(*layout, 3)
    if len(overall_accuracies) > 1:
        accuracy_diff = np.diff(overall_accuracies)
        plt.plot(epochs[1:], accuracy_diff, 'g-', linewidth=1.5, label='Accuracy Change')
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)

        # 标记准确率下降的点
        decline_indices = np.where(accuracy_diff < 0)[0]
        if len(decline_indices) > 0:
            decline_epochs = [epochs[i + 1] for i in decline_indices]
            decline_values = [accuracy_diff[i] for i in decline_indices]
            plt.scatter(decline_epochs, decline_values, color='red', s=50,
                        zorder=5, label='Decline Points')

        plt.xlabel('Training Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('ΔAccuracy', fontsize=12, fontweight='bold')
        plt.title('Validation Accuracy Change Rate', fontsize=14, fontweight='bold')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=10)

    else:
        plt.title("Accuracy Change Rate")
        plt.text(0.5, 0.5, "Requires at least two epochs", ha="center", va="center",
                 transform=plt.gca().transAxes)

    if test_recall is not None:
        ax = plt.subplot(*layout, 4)
        values = [test_recall[name] for name in class_names]
        bars = ax.bar(class_names, values, color="#25689d", width=0.58)
        ax.bar_label(bars, labels=[f"{value:.2%}" for value in values], padding=4)
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.linspace(0, 1, 6), [f"{i}%" for i in range(0, 101, 20)])
        ax.set_ylabel("Recall")
        ax.set_title("Test Recall by Cell Type", fontsize=14, fontweight='bold')
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f" 类别准确率曲线图已保存: {save_path}")

    return plt

# ================ 绘制训练损失曲线的函数 ================
def plot_training_curves(epoch_list, train_loss_list, best_epoch, best_loss, save_path='training_curves.png'):
    """
    绘制训练损失曲线并保存
    """
    plt.figure(figsize=(10, 6))

    plt.plot(epoch_list, train_loss_list, 'b-', linewidth=2.5, label='Training Loss')
    plt.xlabel('Training Epoch (Epoch)', fontsize=12, fontweight='bold')
    plt.ylabel('Loss Value (Loss)', fontsize=12, fontweight='bold')
    plt.title(f'Cell Classification Training Loss\nBest Epoch: {best_epoch}, Best Loss: {best_loss:.4f}',
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, linestyle='--', alpha=0.6)

    # 添加条件判断，避免在best_epoch无效时绘制标记
    if best_epoch > 0 and best_loss < float('inf') and best_epoch <= len(train_loss_list):
        plt.axvline(x=best_epoch, color='red', linestyle=':', alpha=0.7,
                    label=f'Best Epoch: {best_epoch}')
        # 确保索引正确（epoch_list从1开始）
        idx = best_epoch - 1
        if idx >= 0 and idx < len(train_loss_list):
            plt.scatter(best_epoch, best_loss, color='red', s=150, marker='*',
                        edgecolors='black', zorder=5)

    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return plt

# data
def validation_split(dataset, transform, fraction, seed):
    rng = random.Random(seed)
    train = copy(dataset)
    validation = copy(dataset)
    train.samples = []
    validation.samples = []
    validation.transform = transform
    for label in range(len(dataset.class_names)):
        samples = [sample for sample in dataset.samples if sample[1] == label]
        if len(samples) < 2:
            raise ValueError(f"At least two images required for {dataset.class_names[label]}")
        rng.shuffle(samples)
        count = min(len(samples) - 1, max(1, round(len(samples) * fraction)))
        validation.samples.extend(samples[:count])
        train.samples.extend(samples[count:])
    return train, validation


@torch.inference_mode()
def evaluate_validation(model, batches, accelerator, num_classes):
    model.eval()
    counts = torch.zeros(num_classes ** 2, dtype=torch.long, device=accelerator.device)
    for images, labels in batches:
        predicted = model(images).argmax(dim=1)
        labels, predicted = accelerator.gather_for_metrics((labels, predicted))
        counts += torch.bincount(labels * num_classes + predicted, minlength=counts.numel())
    matrix = counts.reshape(num_classes, num_classes)
    return matrix.trace().item() / matrix.sum().item(), (matrix.diagonal() / matrix.sum(1)).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["A", "B"], required=True)
    parser.add_argument("--bt549-weight", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--balanced-sampling", action="store_true", help="Equal expected sampling probability per class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.bt549_weight <= 0:
        parser.error("--bt549-weight must be positive")
    args.data_dir = args.data_dir or PROJECT_DIR / (
        "All_Cells_Set_plus_A" if args.group == "A" else "All_Cells_Set_plus_B_quality")
    args.output_dir = args.output_dir or PROJECT_DIR / "runs" / f"targeted_{args.group}_w{args.bt549_weight:g}"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory contains previous results. Choose a fresh --output-dir.")

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    from accelerate.utils import set_seed
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # EVALUATE_VALIDATION = True  # 是否在训练时评估验证集准确率
    # VALIDATION_DIR = r'All_Cells_Set/Testing Set'  # 验证集路径（相对路径）

    # ================ GPU设备设置 ================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        # 清空GPU缓存
        torch.cuda.empty_cache()
    else:
        print("警告: 未检测到GPU，将使用CPU训练。性能会较慢。")

    print("=" * 60)

    # 定义图片的预处理步骤
    transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


    # 数据集定义
    try:
        train_dataset = CellDataset(
            image_dir=args.data_dir / "Training Set",
            transform=transform
        )

        eval_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        train_dataset, validation_dataset = validation_split(
            train_dataset, eval_transform, args.val_fraction, args.seed)
        validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False)
        print(f"Training images: {len(train_dataset)} | Validation images: {len(validation_dataset)}")
        sampler = None
        if args.balanced_sampling:
            labels = torch.tensor([label for _, label in train_dataset.samples])
            counts = torch.bincount(labels, minlength=len(train_dataset.class_names))
            weights = 1.0 / counts[labels].double()
            sampler = WeightedRandomSampler(
                weights, num_samples=len(labels), replacement=True,
                generator=torch.Generator().manual_seed(args.seed))
            print(f"Balanced sampling enabled. Training counts: {counts.tolist()}")
        dataloader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=4,
            pin_memory=True
        )

        print(f"数据加载成功! 批次数量: {len(dataloader)}")

    except Exception as e:
        print(f"数据加载失败: {e}")
        print("请检查:")
        print("1. cells_class_3.json 文件是否存在且格式正确")
        print("2. 数据目录路径是否正确")
        print("3. 目录结构是否符合: Training Set/类别名/图片文件")
        exit(1)

    # 模型配置 - 根据细胞数据调整参数
    try:
        with open(PROJECT_DIR / 'cells_class_3.json', 'r', encoding='utf-8') as f:
            cell_classes = json.load(f)
        num_cell_classes = len(cell_classes)
        print(f"检测到 {num_cell_classes} 个细胞类别: {cell_classes}")
    except:
        print("无法读取 cells_class_3.json，默认使用3个类别")
        num_cell_classes = 3

    # 创建Vision Transformer模型
    from vit_pytorch.vit_with_decorr import ViT

    vit = ViT(
        dim=256,
        num_classes=num_cell_classes,
        image_size=224,
        patch_size=16,
        depth = 6,
        heads = 8,
        dim_head = 64,
        mlp_dim=256 * 4,
    )
    print(f"模型创建成功! 参数量: {sum(p.numel() for p in vit.parameters()):,}")

    # ================ 将模型移动到指定设备 ================
    vit = vit.to(device)
    print(f"模型已移动到: {device}")


    # 创建优化器，用于更新模型参数
    from torch.optim import Adam

    optim = Adam(
        vit.parameters(),
        lr = LEARNING_RATE,
        weight_decay = 1e-4
    )
    scheduler = ReduceLROnPlateau(
        optim,
        mode='max',
        factor=0.5,
        patience=8,
        min_lr=1e-6
    )


    # prepare

    from accelerate import Accelerator

    accelerator = Accelerator(mixed_precision='fp16' if device.type == 'cuda' else 'no')

    vit, optim, dataloader, validation_loader, scheduler = accelerator.prepare(
        vit, optim, dataloader, validation_loader, scheduler)
    if accelerator.is_main_process:
        with (args.output_dir / "validation_split.json").open("w", encoding="utf-8") as file:
            json.dump({"seed": args.seed, "fraction": args.val_fraction,
                       "train": train_dataset.samples, "validation": validation_dataset.samples},
                      file, ensure_ascii=False, indent=2)

    # experiment

    import wandb

    wandb.init(
        project='cell-classification',
        mode = 'disabled' if not TRACK_EXPERIMENT_ONLINE else 'online'
    )

    wandb.run.name = 'cell_vit_decorr'

    # ================ 初始化最佳损失记录 ================
    best_loss = float('inf')
    best_epoch = -1
    val_accuracy_list = []
    class_accuracies_history = {}

    for class_name in cell_classes:
        class_accuracies_history[class_name] = []


    print("开始训练细胞分类模型...")
    print("保存策略: 每20轮保存一次检查点，最佳模型按验证准确率选择")
    print("=" * 60)

    # ================ 初始化训练记录列表 ================
    epoch_list = []
    train_loss_list = []
    best_selection_score = -1.0
    best_val_accuracy = -1.0
    best_val_epoch = -1

    # 训练开始前初始化 class_accuracies_history
    for class_name in cell_classes:
        class_accuracies_history[class_name] = []

    # loop
    for epoch in range(args.epochs):
        vit.train()
        epoch_total_loss = 0
        total_batches = 0

        # 【3 类模式】默认等权重，后续可按需调整（如 MCF10A 易混淆可提高权重）
        # 【9 类模式切换时】取消下方注释，注释掉等权重行
        # class_weights = torch.tensor([1.0, 1.0, 1.5]).to(device)  # BT549, MB231, MCF10A
        class_weights = torch.ones(num_cell_classes).to(device)
        class_weights[cell_classes.index("BT549")] = args.bt549_weight

        for batch_idx, (images, labels) in enumerate(dataloader):
            logits = vit(images)
            loss = F.cross_entropy(logits,
                                   labels,
                                   weight=class_weights,
                                   label_smoothing=0.1
                                   )
            total_loss = loss

            wandb.log({
                'loss': loss.item(),
                'total_loss': total_loss.item(),
                'epoch': epoch,
                'batch': batch_idx
            })

            if batch_idx % 10 == 0:
                accelerator.print(
                    f'Epoch {epoch + 1}/{args.epochs} | Batch {batch_idx}/{len(dataloader)} | loss: {loss.item():.3f}')
            accelerator.backward(total_loss)
            optim.step()
            optim.zero_grad()

            epoch_total_loss += loss.item()
            total_batches += 1

        avg_loss = epoch_total_loss / total_batches if total_batches > 0 else 0
        accelerator.print(f'Epoch {epoch + 1}/{args.epochs} 完成 | 平均损失: {avg_loss:.3f}')

        # ================ 将损失值和epoch编号添加到列表中 ================
        epoch_list.append(epoch + 1)
        train_loss_list.append(avg_loss)
        val_accuracy, class_accuracy = evaluate_validation(
            vit, validation_loader, accelerator, num_cell_classes)
        val_accuracy_list.append(val_accuracy)
        for name, accuracy in zip(cell_classes, class_accuracy):
            class_accuracies_history[name].append(accuracy)
        scheduler.step(val_accuracy)
        accelerator.print(f"Epoch {epoch + 1}/{args.epochs} | Validation accuracy: {val_accuracy:.2%}")
        bt_index = cell_classes.index("BT549")
        selection_score = (2 * class_accuracy[bt_index] + sum(
            value for index, value in enumerate(class_accuracy) if index != bt_index)) / 4
        improved = selection_score > best_selection_score
        if improved:
            best_selection_score = selection_score
        if improved:
            best_val_epoch, best_val_accuracy = epoch + 1, val_accuracy
        if avg_loss < best_loss:
            best_loss, best_epoch = avg_loss, epoch + 1

        # ================ 模型保存策略 ================
        # 1. 每20轮保存一次检查点
        if ((epoch + 1) % 20 == 0 or epoch + 1 == args.epochs) and accelerator.is_main_process:
            model_state = vit.module.state_dict() if hasattr(vit, 'module') else vit.state_dict()

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model_state,
                'optimizer_state_dict': optim.state_dict(),
                'loss': avg_loss,
                'class_names': train_dataset.class_names,
                 'selection_score': selection_score,
                'bt549_loss_weight': args.bt549_weight,
                'val_accuracy': val_accuracy_list[-1] if val_accuracy_list else 0.0,
                'class_accuracies': class_accuracies_history
            }
            checkpoint_path = f'cell_vit_epoch_{epoch + 1}.pth'
            torch.save(checkpoint, args.output_dir / checkpoint_path)
            print(f" 已保存第 {epoch + 1} 轮模型: {checkpoint_path}")

        if improved and accelerator.is_main_process:
            model_state = vit.module.state_dict() if hasattr(vit, 'module') else vit.state_dict()
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model_state,
                'optimizer_state_dict': optim.state_dict(),
                'loss': avg_loss,
                'class_names': train_dataset.class_names,
                'best_epoch': best_val_epoch,
                'best_loss': best_loss,
                 'selection_score': selection_score,
                'bt549_loss_weight': args.bt549_weight,
                'val_accuracy': val_accuracy_list[-1] if val_accuracy_list else 0.0,
                'class_accuracies': class_accuracies_history
            }
            best_checkpoint_path = 'cell_vit_best.pth'
            torch.save(best_checkpoint, args.output_dir / best_checkpoint_path)
            print(f"最佳验证权重: epoch={best_val_epoch}, accuracy={best_val_accuracy:.2%}")
            print(f"   已保存为: {best_checkpoint_path}")

        accelerator.print(
            f'Epoch {epoch + 1}/{args.epochs} 完成 | 平均损失: {avg_loss:.3f} | 最佳损失: {best_loss:.3f} (epoch {best_epoch})')

        wandb.log({
            'epoch_avg_loss': avg_loss,
            'best_loss': best_loss,
            'best_epoch': best_epoch
        })

    # ================ 保存训练历史数据（包含类别准确率） ================
    if accelerator.is_main_process and len(epoch_list) > 0:
        training_history = {
            'epochs': epoch_list,
            'train_loss': train_loss_list,
            'val_accuracy': val_accuracy_list,
            'class_accuracies': class_accuracies_history,
            'best_epoch': best_epoch,
            'best_loss': best_loss,
            'best_val_epoch': best_val_epoch,
            'best_val_accuracy': best_val_accuracy,
             'class_names': cell_classes,
            'selection_rule': '(2*BT549_recall + MB231_recall + MCF10A_recall)/4',
            'bt549_loss_weight': args.bt549_weight,
            'best_selection_score': best_selection_score,
        }
        with open(args.output_dir / 'training_history.json', 'w', encoding='utf-8') as f:
            json.dump(training_history, f, indent=2, ensure_ascii=False)
        print(f"\n 训练历史数据已保存: training_history.json")


    # ================ 训练结束后生成最终图表 ================
    if accelerator.is_main_process and len(epoch_list) > 0:
        plot_class_accuracy_curves(
            epoch_list, val_accuracy_list, class_accuracies_history, cell_classes,
            best_val_epoch, best_val_accuracy, args.output_dir / "final_training_curves.png")
        plt.close()

        simple_plot_path = 'training_loss_curve.png'
        plot_training_curves(epoch_list, train_loss_list, best_epoch, best_loss, args.output_dir / simple_plot_path)
        print("\n" + "=" * 60)
        print(" 训练统计信息:")
        print(f"   训练轮次: {len(epoch_list)}")
        print(f"   初始损失: {train_loss_list[0]:.4f}")
        print(f"   最终损失: {train_loss_list[-1]:.4f}")
        print(
            f"   损失降低: {train_loss_list[0] - train_loss_list[-1]:.4f} ({((train_loss_list[0] - train_loss_list[-1]) / train_loss_list[0] * 100):.1f}%)")
        if len(train_loss_list) > 1:
            avg_decrease = (train_loss_list[0] - train_loss_list[-1]) / (len(train_loss_list) - 1)
            print(f"   平均每轮降低: {avg_decrease:.4f}")
        print("=" * 60)



    print("=" * 60)
    print(f"训练完成!")
    print(f"最佳模型: epoch {best_val_epoch}, 验证准确率 {best_val_accuracy:.2%}")
    print(f"最佳模型文件: {args.output_dir / best_checkpoint_path}")
    print("=" * 60)

    print("GPU使用验证:")
    print(f"- torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"- 模型所在设备: {next(vit.parameters()).device}")
    print("=" * 60)

if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
