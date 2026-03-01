PyTorch来构建小麦虫害分类数据集模型进行小麦虫害分类 分类识别检测 麦长管蚜 麦二叉蚜 燕麦蚜 麦红吸浆虫 小麦红蜘蛛 长腿蜘蛛螨等
@[toc]


**数据集描述：**

**小麦虫害分类数据集，包括9个类别共3418张图像：麦长管蚜（english grain aphid）、麦二叉蚜（green bug）、燕麦蚜（bird cherry-oataphid）、麦红吸浆虫（wheat blossom midge）、小麦红蜘蛛（penthaleus major）、长腿蜘蛛螨（longlegged spider mite）、小麦根皮蓟马（wheat phloeothrips）、麦叶蜂（wheat sawfly）、麦黑斑潜叶蝇（cerodonta denticornis），训练集、验证集、测试集分别有2048、340、1030张**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c28a18e6a8b645ccbbf89c18169952c3.jpeg)
小麦虫害分类数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7f408d6463254989a0180fa75f6bc513.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/35331e3d81154d47bcc4c8f74a59477b.jpeg)
小麦虫害分类数据集是一个非常有价值的数据集，特别适用于农业领域的计算机视觉任务，比如病虫害识别。基于你提供的信息，这个数据集包括9个类别共3418张图像，已经划分好了训练集、验证集和测试集，如何使用深度学习方法（以PyTorch为例）来构建一个模型进行虫害分类。

### 一、环境配置

首先，确保你的环境中安装了必要的库：

```bash
pip install torch torchvision torchaudio matplotlib numpy scikit-learn
```

### 二、数据准备

假设同学你的数据集文件夹结构如下：

```
wheat_pest_dataset/
├── train/
│   ├── english_grain_aphid/
│   ├── green_bug/
│   ├── bird_cherry_oataphid/
│   ├── wheat_blossom_midge/
│   ├── penthaleus_major/
│   ├── longlegged_spider_mite/
│   ├── wheat_phloeothrips/
│   ├── wheat_sawfly/
│   └── cerodonta_denticornis/
├── val/
│   ├── ... (类似train目录)
└── test/
    ├── ... (类似train目录)
```

#### 创建自定义Dataset类

```python
import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class WheatPestDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))
        self.image_paths = []
        self.labels = []

        for idx, cls in enumerate(self.classes):
            cls_dir = os.path.join(root_dir, cls)
            for img_name in os.listdir(cls_dir):
                self.image_paths.append(os.path.join(cls_dir, img_name))
                self.labels.append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label
```

#### 数据增强与加载

```python
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = WheatPestDataset(root_dir='path/to/train', transform=transform)
val_dataset = WheatPestDataset(root_dir='path/to/val', transform=transform)
test_dataset = WheatPestDataset(root_dir='path/to/test', transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
```

### 三、模型构建与训练

这里我们使用预训练的ResNet50作为基础模型。

```python
import torch.nn as nn
import torchvision.models as models

def build_model(num_classes=9):
    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
```

#### 训练函数

```python
from tqdm import tqdm

def train_model(model, criterion, optimizer, dataloaders, num_epochs=25):
    best_acc = 0.0
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in tqdm(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                # 可以在这里保存最佳模型权重
                torch.save(model.state_dict(), 'best_model.pth')

    print(f'Best val Acc: {best_acc:.4f}')
```

#### 开始训练

```python
dataloaders = {'train': train_loader, 'val': val_loader}
train_model(model, criterion, optimizer, dataloaders, num_epochs=25)
```

### 四、模型评估

在测试集上评估模型性能。

```python
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the network on the test images: {100 * correct / total}%')
```


