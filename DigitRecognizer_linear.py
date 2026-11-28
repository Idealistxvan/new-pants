import torch
from torch import nn,optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import pandas as pd
from torch.utils.data import Dataset, DataLoader

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        self.fc1 = nn.Linear(28*28,64)
        self.fc2 = nn.Linear(64,10)

    def forward(self,x):
        x = self.dropout1(x)
        x = self.fc1(x)
        x = torch.relu(x)

        x = self.dropout2(x)
        x = self.fc2(x)
        return x

class CSVDataset(Dataset):
    def __init__(self, csv_file):
        self.df = pd.read_csv(csv_file)
        self.data = self.df.values
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        row = self.data[idx]
        features = torch.tensor(row[1:], dtype=torch.float)/255
        label = torch.tensor(row[0], dtype=torch.long)
        return features, label

def create_dataLoader(csv_file,batch_size,shuffle):
    dataset = CSVDataset(csv_file)
    dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=shuffle)
    return dataloader

def train(model,dataloader,loss_fn,optimizer,epoch,device,save_path):
    model.train()
    model.train()
    loss_sum = 0
    for x,y in dataloader:
        x,y = x.to(device),y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits,y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
    epoch_loss = loss_sum / len(dataloader)
    cur_lr = optimizer.param_groups[0]["lr"]   # 本 epoch 实际使用的学习率                          # ✅ 一个 epoch 只走一步，必须在 batch 循环外
    # torch.save(model.state_dict(), save_path)
    print(f"Epoch {epoch}, loss: {epoch_loss:.4f}, lr: {cur_lr:.6f}")

def test(model,dataloader,device):
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for img,true_label in dataloader:
            img = img.to(device)
            true_label = true_label.to(device)
            out = model(img)
            pred = torch.argmax(out, dim=1)
            total += true_label.shape[0]
            correct += (pred == true_label).sum().item()
    if total == 0:
        print("测试数据集为空")
    else:
        print(f"测试总数为：{total},正确数为：{correct},正确率为：{correct/total*100}%")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataloader_train = create_dataLoader(csv_file='data/MNIST/raw/mnist_test.csv',batch_size=64,shuffle=True)
    dataloader_test = create_dataLoader(csv_file="data/MNIST/raw/mnist_test.csv", batch_size=64, shuffle=False)
    model = Model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    epochs = 20
    optimizer = optim.SGD(model.parameters(),lr=0.01)
    scheduler = CosineAnnealingLR(optimizer,T_max=epochs)
    save_path = "mnist_model_weights.pth"
    for epoch in range(1, epochs + 1):
        train(model,dataloader_train,loss_fn,optimizer,epoch,device,save_path)
        test(model, dataloader_test, device)
        scheduler.step()
    #print(f"模型权重已保存到 {save_path}")

if __name__ == "__main__":
    main()