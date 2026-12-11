import torch
import os
import copy
from torch import nn
from typing import Callable, Optional, Tuple, Union
import matplotlib.pyplot as plt
from typing import Union, List, Tuple, Dict, Any, AnyStr
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE


# 设置全局样式（学术论文风格）

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2

def plot_gallery(title, images, n_col: Optional[int] = 3, n_row: Optional[int] = 2, cmap=plt.cm.gray):
    fig, axs = plt.subplots(
        nrows=n_row,
        ncols=n_col,
        figsize=(2.0 * n_col, 2.3 * n_row),
        facecolor="white",
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.02, hspace=0, wspace=0)
    fig.set_edgecolor("black")
    fig.suptitle(title, size=16)
    for ax, vec in zip(axs.flat, images):
        vmax = max(vec.max(), -vec.min())
        im = ax.imshow(
            vec.reshape((64, 64)),
            cmap=cmap,
            interpolation="nearest",
            vmin=-vmax,
            vmax=vmax,
        )
        ax.axis("off")

    fig.colorbar(im, ax=axs, orientation="horizontal", shrink=0.99, aspect=40, pad=0.01)
    plt.show()


def binary_crossentropy(
    y_pred: torch.Tensor,
    y_true: torch.Tensor
    ) -> torch.Tensor:

    return -torch.mean(y_true * torch.log(y_pred) + (1 - y_true) * torch.log(1 - y_pred))

def multiclass_crossentropy(
    y_pred: torch.Tensor,
    y_true: torch.Tensor
    ) -> torch.Tensor:

    return -torch.mean(torch.sum(y_true * torch.log(y_pred), dim=1))


class AdamOptimizer():
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, param in enumerate(self.params):
            if param.grad is None:
                continue

            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * param.grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (param.grad ** 2)

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            param.data -= self.lr * m_hat / (torch.sqrt(v_hat) + self.epsilon)

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()

# def plot_tsne(model, features, labels, num_classes, device, title='t-SNE Visualization', save_path="./figure_plot/learn_results/tsne.pdf"):
#     """
#     绘制测试数据在最佳模型上的t-SNE降维图，使用倒数第二层特征（MixerStack 输出）

#     参数:
#         model: 训练好的最佳模型 (MLP_Mixer 或 MLP_Mixer_plot)
#         features: 测试数据特征 (torch.Tensor)
#         labels: 测试数据真实标签 (torch.Tensor)
#         num_classes: 类别数量 (int)
#         device: 计算设备 (torch.device)
#         title: 图表标题 (str)
#         save_path: 保存PDF文件的路径 (str)
#     """
#     # 确保模型和数据在正确的设备上
#     model = model.to(device)
#     features = features.to(device)
#     labels = labels.to(device)

#     # 获取倒数第二层特征表示（MixerStack 输出）
#     model.eval()
#     with torch.no_grad():
#         # 手动调用模型子模块
#         x = model.ImageToPatch(features)  # [B, n_tokens, n_pixels]
#         x = model.PerPatchMLP(x)         # [B, n_tokens, n_channel]
#         embeddings = model.MixerStack(x) # [B, n_tokens, n_channel]
#         # 展平为 [B, n_tokens * n_channel] 以供 t-SNE 使用
#         embeddings = embeddings.view(embeddings.size(0), -1)

#     # 转换为numpy数组
#     X = embeddings.cpu().numpy()
#     y = labels.cpu().numpy()

#     # t-SNE降维
#     tsne = TSNE(n_components=2,
#                 perplexity=30,
#                 random_state=42,
#                 n_iter=1000)
#     X_tsne = tsne.fit_transform(X)

#     # 创建调色板（Nature风格低饱和度配色）
#     palette = sns.color_palette("husl", num_classes)

#     # 绘制t-SNE图
#     plt.figure(figsize=(5, 4))
#     scatter = sns.scatterplot(
#         x=X_tsne[:, 0],
#         y=X_tsne[:, 1],
#         hue=y,
#         palette=palette,
#         s=150,
#         alpha=0.7,
#         edgecolor='none',
#         linewidth=0
#     )

#     # 添加图例和标题
#     plt.title(title, fontsize=14, pad=20)
#     plt.xlabel('t-SNE Dimension 1', fontsize=12)
#     plt.ylabel('t-SNE Dimension 2', fontsize=12)
#     plt.legend(title='Class', bbox_to_anchor=(1.05, 1), loc='upper left')

#     # 优化显示
#     sns.despine()

#     # 保存为PDF
#     if save_path is not None:
#         plt.savefig(save_path, bbox_inches='tight', dpi=300)

#     plt.show()
#     plt.close()

def plot_tsne(model, features, labels, num_classes, device, title='t-SNE Visualization', save_dir="./figure_plot/learn_results", filename="tsne.pdf"):
    """
    绘制测试数据在最佳模型上的t-SNE降维图

    参数:
        model: 训练好的最佳模型
        features: 测试数据特征 (torch.Tensor)
        labels: 测试数据真实标签 (torch.Tensor)
        num_classes: 类别数量 (int)
        device: 计算设备 (torch.device)
        title: 图表标题 (str)
        save_dir: 保存PDF文件的目录 (str)
        filename: 保存PDF文件的文件名 (str)
    """
    # 确保模型和数据在正确的设备上
    model = model.to(device)
    features = features.to(device)
    labels = labels.to(device)

    # Use explicit features when provided; otherwise use model outputs (logits).
    model.eval()
    with torch.no_grad():
        if hasattr(model, 'get_features'):  # 如果模型有特征提取方法
            embeddings = model.get_features(features)
        else:  # MLP_Mixer uses its six-dimensional classification logits here.
            embeddings = model(features)

    # 转换为numpy数组
    X = embeddings.cpu().numpy()
    y = labels.cpu().numpy()

    # t-SNE降维
    # scikit-learn >= 1.5 renamed n_iter to max_iter.
    try:
        tsne = TSNE(n_components=2,
                    perplexity=30,
                    random_state=42,
                    max_iter=1000)
    except TypeError:
        tsne = TSNE(n_components=2,
                    perplexity=30,
                    random_state=42,
                    n_iter=1000)
    X_tsne = tsne.fit_transform(X)

    # 创建调色板（Nature风格低饱和度配色）
    palette = sns.color_palette("husl", num_classes)

    # 绘制t-SNE图
    plt.figure(figsize=(5, 4))
    scatter = sns.scatterplot(
        x=X_tsne[:, 0],
        y=X_tsne[:, 1],
        hue=y,
        palette=palette,
        s=150,
        alpha=0.9,
        edgecolor='black',
        linewidth=0.3
    )

    # 添加图例和标题
    plt.title(title, fontsize=14, pad=20)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    legend = plt.legend(title='Class', bbox_to_anchor=(1.05, 1), loc='upper left')

    # 优化显示
    # plt.grid(True, alpha=0.3)
    # sns.despine()

    # 检查并创建保存路径的目录
    if save_dir is not None and filename is not None:
        os.makedirs(save_dir, exist_ok=True)  # Create directory if it doesn't exist
        np.savez_compressed(os.path.join(save_dir, "tsne_data.npz"),
                            embeddings=X, labels=y, coordinates=X_tsne)
        save_path = os.path.join(save_dir, filename)  # Combine directory and filename
        plt.savefig(save_path, bbox_inches='tight', dpi=300)

    plt.show()
    plt.close()

def plot_confusion_matrix(model, features, labels, num_classes, device, normalize=True, title='Confusion Matrix', save_path="./figure_plot/learn_results/confusion_matrix.pdf", exclude_label=5):
    """
    绘制混淆矩阵的函数

    参数:
        model: 训练好的PyTorch模型
        features: 测试数据特征 (torch.Tensor)
        labels: 测试数据真实标签 (torch.Tensor)
        num_classes: 类别数量 (int)
        device: 计算设备 (torch.device)
        normalize: 是否归一化混淆矩阵 (bool)
        title: 图表标题 (str)
        save_path: 保存PDF文件的路径 (str), 如果为None则不保存
        exclude_label: 要排除的标签 (int), 如果为None则不排除任何标签
    """
    # 确保模型和数据在正确的设备上
    model = model.to(device)
    features = features.to(device)
    labels = labels.to(device)

    # 获取预测结果
    model.eval()
    with torch.no_grad():
        outputs = model(features)
        _, preds = torch.max(outputs, 1)

    # 转换为numpy数组
    y_true = labels.cpu().numpy()
    y_pred = preds.cpu().numpy()

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))

    # 如果需要排除特定标签
    if exclude_label is not None:
        # 创建不包括exclude_label的索引
        keep_indices = [i for i in range(num_classes) if i != exclude_label]
        cm = cm[keep_indices][:, keep_indices]
        num_classes -= 1  # 更新类别数量

    # 如果需要归一化
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'

    # 创建不包括exclude_label的类别标签
    class_labels = [str(i) for i in range(num_classes + 1) if i != exclude_label] if exclude_label is not None else np.arange(num_classes)


    light_blue = LinearSegmentedColormap.from_list("light_blue", ["#E6F0FF", "#5E9EFF"])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=light_blue,
                xticklabels=class_labels,
                yticklabels=class_labels)

    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 保存为PDF文件
    if save_path is not None:
        plt.savefig(save_path, format='pdf', bbox_inches='tight')

    plt.show()
    plt.close()


def calculate_class_accuracy(model: nn.Module,
                            test_features: torch.Tensor,
                            test_labels: torch.Tensor,
                            num_classes: int,
                            device: torch.device):
    model.eval()
    class_correct = torch.zeros(num_classes, dtype=torch.float).to(device)
    class_total = torch.zeros(num_classes, dtype=torch.float).to(device)

    with torch.no_grad():
        outputs = model(test_features.to(device))
        _, predicted = torch.max(outputs, 1)

        # 计算每个类别的准确率
        for c in range(num_classes):
            mask = (test_labels.to(device) == c)
            if mask.any():
                class_correct[c] = (predicted[mask] == test_labels.to(device)[mask]).sum()
                class_total[c] = mask.sum()

    # 打印每个类别的准确率
    for c in range(num_classes):
        if class_total[c] > 0:
            acc = class_correct[c].item() / class_total[c].item()
            print(f'Class {c}: {acc:.4f} ({int(class_correct[c])}/{int(class_total[c])})')
        else:
            print(f'Class {c}: N/A (no samples)')


def train(
    training_features: torch.Tensor,
    training_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    epochs: int,
    args,
    device: torch.device,
    reference_train_logits: torch.Tensor = None):  # 添加device参数

    # 将数据移动到指定设备
    training_features = training_features.to(device)
    training_labels = training_labels.to(device)
    test_features = test_features.to(device)
    test_labels = test_labels.to(device)
    model = model.to(device)  # 确保模型也在设备上

    training_loss: List[float] = []
    test_loss: List[float] = []
    training_accuracy: List[float] = []
    test_accuracy: List[float] = []
    best_model_state = None  # 初始化为None

    num_classes = 6
    best_test_acc = 0.0
    best_selection_score = None
    best_epoch = -1

    if not os.path.exists("checkpoint"):
        os.makedirs("checkpoint")

    for epoch in range(epochs):
        model.train()

        # 确保数据在设备上
        training_ypred = model(training_features)
        if getattr(args, 'loss_mode', 'cross_entropy') == 'worst_class':
            sample_losses = torch.nn.functional.cross_entropy(
                training_ypred, training_labels, reduction='none')
            per_class_losses = torch.stack([
                sample_losses[training_labels == class_id].mean()
                for class_id in torch.unique(training_labels)
            ])
            train_loss = (sample_losses.mean()
                          + getattr(args, 'worst_class_weight', 1.0)
                          * per_class_losses.max())
        else:
            if getattr(args, 'new_class_weight', 1.0) != 1.0:
                sample_losses = torch.nn.functional.cross_entropy(
                    training_ypred, training_labels, reduction='none')
                sample_weights = torch.ones_like(sample_losses)
                sample_weights[training_labels == getattr(args, 'new_class', -1)] = getattr(
                    args, 'new_class_weight', 1.0)
                train_loss = (sample_losses * sample_weights).sum() / sample_weights.sum()
            else:
                train_loss = loss_function(training_ypred, training_labels)

        if reference_train_logits is not None and getattr(args, 'distill_weight', 0.0) > 0:
            preserve_mask = ((training_labels != getattr(args, 'unlearn_class', -1))
                             & (training_labels != getattr(args, 'new_class', -1)))
            distill_loss = torch.nn.functional.mse_loss(
                training_ypred[preserve_mask],
                reference_train_logits.to(device)[preserve_mask])
            train_loss = train_loss + getattr(args, 'distill_weight', 1.0) * distill_loss

        compactness_weight = getattr(args, 'logit_compactness_weight', 0.0)
        if compactness_weight > 0:
            compactness_terms = []
            for class_id in torch.unique(training_labels):
                class_logits = training_ypred[training_labels == class_id]
                class_center = class_logits.mean(dim=0, keepdim=True)
                compactness_terms.append((class_logits - class_center).pow(2).mean())
            compactness_loss = torch.stack(compactness_terms).mean()
            train_loss = train_loss + compactness_weight * compactness_loss

        new_class_compactness_weight = getattr(args, 'new_class_compactness_weight', 0.0)
        if new_class_compactness_weight > 0:
            new_class_mask = training_labels == getattr(args, 'new_class', -1)
            new_class_logits = training_ypred[new_class_mask]
            new_class_center = new_class_logits.mean(dim=0, keepdim=True)
            new_class_compactness = (new_class_logits - new_class_center).pow(2).mean()
            train_loss = train_loss + new_class_compactness_weight * new_class_compactness
        training_loss.append(train_loss.item())

        _, predicted = torch.max(training_ypred, 1)
        correct = (predicted == training_labels).sum().item()
        accuracy = correct / training_labels.size(0)
        training_accuracy.append(accuracy)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            test_ypred = model(test_features)
            val_loss = loss_function(test_ypred, test_labels)
            test_loss.append(val_loss.item())

            _, val_predicted = torch.max(test_ypred, 1)
            val_correct = (val_predicted == test_labels).sum().item()
            val_accuracy = val_correct / test_labels.size(0)
            test_accuracy.append(val_accuracy)

            class_accuracies = {}
            for class_id in range(num_classes):
                class_mask = test_labels == class_id
                if class_mask.any():
                    class_accuracies[class_id] = (
                        (val_predicted[class_mask] == test_labels[class_mask]).float().mean().item()
                    )

        selection_metric = getattr(args, 'selection_metric', 'overall')
        if selection_metric == 'min_retain':
            forgotten = {getattr(args, 'unlearn_class', -1)}
            retained_acc = [acc for class_id, acc in class_accuracies.items()
                            if class_id not in forgotten]
            forget_acc = class_accuracies.get(getattr(args, 'unlearn_class', -1), 0.0)
            min_retain_acc = min(retained_acc)
            mean_retain_acc = sum(retained_acc) / len(retained_acc)
            feasible = forget_acc <= getattr(args, 'max_forget_acc', 0.05)
            selection_score = (int(feasible), min_retain_acc, mean_retain_acc,
                               -forget_acc, val_accuracy)
            print(f"  Selection metrics: Forget Acc = {forget_acc:.4f} | "
                  f"Min Retain Acc = {min_retain_acc:.4f} | "
                  f"Mean Retain Acc = {mean_retain_acc:.4f} | Feasible = {feasible}")
        else:
            selection_score = (val_accuracy,)

        if best_selection_score is None or selection_score > best_selection_score:
            best_selection_score = selection_score
            best_test_acc = val_accuracy
            best_epoch = epoch
            # state_dict() 中的张量仍与模型共享存储，必须显式深拷贝，
            # 否则后续 epoch 会把“最佳模型”悄悄改成最后一轮模型。
            best_model_state = copy.deepcopy(model.state_dict())
            # torch.save(best_model_state, f"checkpoint/model_{args.model_name}.pth")


        print(f"Epoch {epoch}: Training Loss = {train_loss.item():.4f} | Test Loss = {val_loss.item():.4f} | Training Acc = {accuracy:.4f} | Test Acc = {val_accuracy:.4f} | Best Test Acc = {best_test_acc:.4f}")


    #     # 加载最佳模型并计算类别准确率
    #     # print("Calculating per-class accuracy for the best model:")
    model.load_state_dict(best_model_state)
    model.eval()
    print(f"Restored best checkpoint from Epoch {best_epoch} using {getattr(args, 'selection_metric', 'overall')} selection")
    calculate_class_accuracy(model, test_features, test_labels, num_classes, device)

    # print("Plotting confusion matrix for test data:")
    # plot_confusion_matrix(model, test_features, test_labels, num_classes, device)

    # 添加在train()函数返回之前
    print("Generating t-SNE visualization for test data:")
    tsne_features = test_features
    tsne_labels = test_labels
    excluded_classes = getattr(args, 'tsne_exclude_classes', [])
    if excluded_classes:
        tsne_mask = ~torch.isin(
            test_labels, torch.tensor(excluded_classes, device=test_labels.device))
        tsne_features = test_features[tsne_mask]
        tsne_labels = test_labels[tsne_mask]
        print(f"Excluding classes from t-SNE: {excluded_classes}")
    tsne_save_dir = getattr(args, 'tsne_save_dir', None) or f"./figure_plot/{args.model_name}"
    plot_tsne(model, tsne_features, tsne_labels, num_classes, device,
            title=f't-SNE of {args.model_name}', save_dir=tsne_save_dir, filename="tsne.pdf")

    return training_loss, test_loss, training_accuracy, test_accuracy



def custom_loss(output, target, class_weights):
    loss = torch.nn.CrossEntropyLoss(reduction='none')(output, target)
    weighted_loss = torch.mul(loss, class_weights[target])
    return torch.mean(weighted_loss)



def train_with_gradient_ascent(
    training_features: torch.Tensor,
    training_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    epochs: int,
    target_classes: List[int],
    class_weight_values: List[float],
    device: torch.device,
    args):

    training_loss: List[float] = []
    test_loss: List[float] = []
    training_accuracy: List[float] = []
    overall_test_accuracy: List[float] = []  # 所有类别的整体准确率
    target_test_accuracy: List[float] = []   # 目标类别的准确率
    other_test_accuracy: List[float] = []     # 其他类别的准确率

    num_classes = 6

    if not os.path.exists("checkpoint"):
        os.makedirs("checkpoint")

    class_weights = torch.ones(num_classes)
    for target_class in target_classes:
        class_weights[target_class] = class_weight_values
    class_weights = class_weights.to(device)

    for epoch in range(epochs):
        model.train()

        # Forward pass
        training_ypred = model(training_features.to(device))
        train_loss = custom_loss(training_ypred, training_labels.to(device), class_weights)
        training_loss.append(train_loss.item())

        _, predicted = torch.max(training_ypred, 1)
        correct = (predicted == training_labels.to(device)).sum().item()
        accuracy = correct / training_labels.size(0)
        training_accuracy.append(accuracy)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        # 测试阶段
        model.eval()
        with torch.no_grad():
            test_ypred = model(test_features.to(device))
            val_loss = loss_function(test_ypred, test_labels.to(device))
            test_loss.append(val_loss.item())

            # 计算整体准确率（所有类别）
            _, val_predicted = torch.max(test_ypred, 1)
            val_correct = (val_predicted == test_labels.to(device)).sum().item()
            overall_acc = val_correct / test_labels.size(0)
            overall_test_accuracy.append(overall_acc)

            # 计算目标类别准确率
            target_mask = torch.isin(test_labels.to(device), torch.tensor(target_classes, device=device))
            if target_mask.any():
                target_preds = val_predicted[target_mask]
                target_labels = test_labels.to(device)[target_mask]
                target_correct = (target_preds == target_labels).sum().item()
                target_acc = target_correct / target_mask.sum().item()
            else:
                target_acc = 0.0
            target_test_accuracy.append(target_acc)

            # 计算其他类别准确率
            other_mask = ~target_mask
            if other_mask.any():
                other_preds = val_predicted[other_mask]
                other_labels = test_labels.to(device)[other_mask]
                other_correct = (other_preds == other_labels).sum().item()
                other_acc = other_correct / other_mask.sum().item()
            else:
                other_acc = 0.0
            other_test_accuracy.append(other_acc)

        print(f"Epoch {epoch}: Train Loss = {train_loss.item():.4f} | Test Loss = {val_loss.item():.4f}")
        print(f"  Train Acc = {accuracy:.4f} | Overall Test Acc = {overall_acc:.4f}")
        print(f"  Target Classes ({target_classes}) Test Acc = {target_acc:.4f}")
        print(f"  Other Classes Test Acc = {other_acc:.4f}")

        # 每个epoch结束时显示详细类别准确率
        print("\nPer-class Test Accuracy:")
        calculate_class_accuracy(model, test_features, test_labels, num_classes, device)
        print("="*50 + "\n")

    best_model_state = model.state_dict()
    save_path = getattr(args, 'save_path', None) or f"checkpoint/best_{args.model_name}_model.pth"
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    torch.save(best_model_state, save_path)

     # 添加在train()函数返回之前
    print("Generating t-SNE visualization for test data:")
    tsne_save_dir = getattr(args, 'tsne_save_dir', None) or f"./figure_plot/{args.model_name}"
    plot_tsne(model, test_features, test_labels, num_classes, device,
            title=f't-SNE of {args.model_name}', save_dir=tsne_save_dir, filename=f"tsne.pdf")


    return training_loss, test_loss, training_accuracy, overall_test_accuracy, target_test_accuracy, other_test_accuracy







def train_from_scratch(
    training_features: torch.Tensor,
    training_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    epochs: int,
    args,
    device: torch.device):  # 添加device参数

    # 将数据移动到指定设备
    training_features = training_features.to(device)
    training_labels = training_labels.to(device)
    test_features = test_features.to(device)
    test_labels = test_labels.to(device)
    model = model.to(device)  # 确保模型也在设备上

    training_loss: List[float] = []
    test_loss: List[float] = []
    training_accuracy: List[float] = []
    overall_test_accuracy: List[float] = []  # 所有类别的整体准确率
    target_test_accuracy: List[float] = []   # 目标类别的准确率
    other_test_accuracy: List[float] = []     # 其他类别的准确率
    best_model_state = None  # 初始化为None

    num_classes = 5


    if not os.path.exists("checkpoint"):
        os.makedirs("checkpoint")

    for epoch in range(epochs):
        model.train()

        # 确保数据在设备上
        training_ypred = model(training_features)
        train_loss = loss_function(training_ypred, training_labels)
        training_loss.append(train_loss.item())

        _, predicted = torch.max(training_ypred, 1)
        correct = (predicted == training_labels).sum().item()
        accuracy = correct / training_labels.size(0)
        training_accuracy.append(accuracy)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

         # 测试阶段
        model.eval()
        with torch.no_grad():
            test_ypred = model(test_features.to(device))
            val_loss = loss_function(test_ypred, test_labels.to(device))
            test_loss.append(val_loss.item())

            # 计算整体准确率（所有类别）
            _, val_predicted = torch.max(test_ypred, 1)
            val_correct = (val_predicted == test_labels.to(device)).sum().item()
            overall_acc = val_correct / test_labels.size(0)
            overall_test_accuracy.append(overall_acc)

            # 计算目标类别准确率
            target_mask = torch.isin(test_labels.to(device), torch.tensor(args.unlearn_class, device=device))
            if target_mask.any():
                target_preds = val_predicted[target_mask]
                target_labels = test_labels.to(device)[target_mask]
                target_correct = (target_preds == target_labels).sum().item()
                target_acc = target_correct / target_mask.sum().item()
            else:
                target_acc = 0.0
            target_test_accuracy.append(target_acc)

            # 计算其他类别准确率
            other_mask = ~target_mask
            if other_mask.any():
                other_preds = val_predicted[other_mask]
                other_labels = test_labels.to(device)[other_mask]
                other_correct = (other_preds == other_labels).sum().item()
                other_acc = other_correct / other_mask.sum().item()
            else:
                other_acc = 0.0
            other_test_accuracy.append(other_acc)

        # print(f"Epoch {epoch}: Train Loss = {train_loss.item():.4f} | Test Loss = {val_loss.item():.4f}")
        # print(f"  Train Acc = {accuracy:.4f} | Overall Test Acc = {overall_acc:.4f}")
        # print(f"  Target Classes ({args.unlearn_class}) Test Acc = {target_acc:.4f}")
        # print(f"  Other Classes Test Acc = {other_acc:.4f}")

        print(f"Epoch {epoch}: Training Loss = {train_loss.item():.4f} | Test Loss = {val_loss.item():.4f} | Training Acc = {accuracy:.4f} | Test Acc = {overall_acc:.4f} | Target Test Acc = {target_acc:.4f} | Remain Test Acc = {other_acc:.4f}")


    best_model_state = model.state_dict()
    save_path = getattr(args, 'save_path', None) or f"checkpoint/model_{args.model_name}.pth"
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    torch.save(best_model_state, save_path)

    # 加载最佳模型并计算类别准确率
    print("Calculating per-class accuracy for the best model:")
    # model.load_state_dict(best_model_state)
    # model.eval()
    calculate_class_accuracy(model, test_features, test_labels, num_classes, device)

    if getattr(args, 'tsne_save_dir', None):
        plot_tsne(model, test_features, test_labels, num_classes, device,
                  title=f't-SNE of {args.model_name}', save_dir=args.tsne_save_dir)
    return training_loss, test_loss, training_accuracy, overall_test_accuracy, target_test_accuracy, other_test_accuracy



def test(
    model: nn.Module,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    model_path: str,
    args=None
):
    """
    加载预训练模型并在测试集上评估性能

    参数:
        model: 模型架构
        test_features: 测试集特征 (N, C, H, W)
        test_labels: 测试集标签 (N,)
        num_classes: 类别数量
        device: 计算设备
        model_path: 预训练模型路径
        args: 命令行参数对象
    """
    # 1. 加载预训练模型[6,8](@ref)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()  # 设置为评估模式

    # 2. 数据准备
    test_features = test_features.to(device)
    test_labels = test_labels.to(device)

    # 3. 评估整体准确率[5,6](@ref)
    with torch.no_grad():
        outputs = model(test_features)
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == test_labels).sum().item()
        accuracy = correct / test_labels.size(0)

    print(f"Loaded model from {model_path}")
    print(f"Overall Test Accuracy: {accuracy:.4f}")

    # 4. 类别准确率分析[1,7](@ref)
    print("\nPer-Class Accuracy:")
    class_correct = torch.zeros(num_classes)
    class_total = torch.zeros(num_classes)

    with torch.no_grad():
        outputs = model(test_features)
        _, predictions = torch.max(outputs, 1)

        for label in range(num_classes):
            mask = (test_labels == label)
            class_total[label] = mask.sum().item()
            class_correct[label] = (predictions[mask] == label).sum().item()

    for i in range(num_classes):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            print(f"Class {i}: {acc:.2f}% ({int(class_correct[i])}/{int(class_total[i])})")

    # 5. 混淆矩阵[1](@ref)
    # print("\nConfusion Matrix:")
    # conf_matrix = torch.zeros(num_classes, num_classes)
    # with torch.no_grad():
    #     for i in range(num_classes):
    #         for j in range(num_classes):
    #             conf_matrix[i, j] = ((test_labels == i) & (predictions == j)).sum().item()
    # print(conf_matrix)
    # 5. 混淆矩阵 (显示百分比)
    print("\nConfusion Matrix (Percentages):")
    conf_matrix = torch.zeros(num_classes, num_classes)
    with torch.no_grad():
        for i in range(num_classes):
            for j in range(num_classes):
                conf_matrix[i, j] = ((test_labels == i) & (predictions == j)).sum().item()

    # Normalize confusion matrix to percentages
    row_sums = conf_matrix.sum(dim=1, keepdim=True)  # Sum of each row (total true samples per class)
    row_sums[row_sums == 0] = 1  # Avoid division by zero for classes with no samples
    conf_matrix_percent = (conf_matrix / row_sums) * 100  # Convert to percentages

    # Print confusion matrix with percentages
    # print(f"{'True\\Pred':<10}", end="")
    print(f"True\\Pred:<10", end="")
    for j in range(num_classes):
        print(f"{j:<10}", end="")
    print()  # Newline
    for i in range(num_classes):
        print(f"{i:<10}", end="")
        for j in range(num_classes):
            print(f"{conf_matrix_percent[i, j]:<10.2f}%", end="")
        print()  # Newline

    # 6. t-SNE可视化[1](@ref)
    print("\nGenerating t-SNE visualization:")
    plot_tsne(model, test_features, test_labels, num_classes, device,
              title=f't-SNE (Test Acc={accuracy:.2f})')
