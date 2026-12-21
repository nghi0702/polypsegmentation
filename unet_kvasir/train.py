import copy, torch, torch.nn as nn
import matplotlib.pyplot as plt
from model import UNet
from dataset import get_loaders

ROOT = r"Kvasir-SEG/Kvasir-SEG"   # sửa cho đúng đường dẫn của bạn
EPOCHS, LR, BATCH = 30, 1e-3, 16

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss, dice, iou = 0.0, 0.0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss += criterion(out, y).item()
        p = out.argmax(1) == 1
        t = y == 1
        inter = (p & t).sum((1, 2)).float()
        union = (p | t).sum((1, 2)).float()
        dice += ((2 * inter + 1e-6) / (p.sum((1, 2)) + t.sum((1, 2)) + 1e-6)).mean().item()
        iou += ((inter + 1e-6) / (union + 1e-6)).mean().item()
    n = len(loader)
    return loss / n, dice / n, iou / n

def show(model, ds, device, n=5):
    model.eval()
    for i in range(n):
        img, gt = ds[i]
        with torch.no_grad():
            pred = model(img.unsqueeze(0).to(device)).argmax(1).squeeze(0).cpu()
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        for a, im, t in zip(ax, [img.squeeze(0), gt, pred], ["Input", "Ground Truth", "Prediction"]):
            a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
        plt.savefig(f"pred_{i}.png"); plt.close()

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_loader, val_loader, test_loader, test_ds = get_loaders(ROOT, BATCH)
    model = UNet(1, 2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_loss, best_wts = float("inf"), copy.deepcopy(model.state_dict())
    for epoch in range(EPOCHS):
        model.train(); tr = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
            tr += loss.item()
        val_loss, val_dice, val_iou = evaluate(model, val_loader, criterion, device)
        if val_loss < best_loss:
            best_loss, best_wts = val_loss, copy.deepcopy(model.state_dict())
            torch.save(best_wts, "best_unet.pth")
        print(f"Epoch {epoch+1}/{EPOCHS} | train {tr/len(train_loader):.4f} | "
              f"val {val_loss:.4f} | dice {val_dice:.4f} | iou {val_iou:.4f}")

    model.load_state_dict(best_wts)
    t_loss, t_dice, t_iou = evaluate(model, test_loader, criterion, device)
    print(f"TEST | loss {t_loss:.4f} | dice {t_dice:.4f} | iou {t_iou:.4f}")
    show(model, test_ds, device)