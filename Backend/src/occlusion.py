import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def occlusion_test(model, image, patch_size=7):
    """Measure confidence changes when image regions are hidden."""
    model.eval()

    with torch.no_grad():
        original = model(image).softmax(dim=1)
        predicted_class = original.argmax(dim=1).item()
        original_confidence = original[0, predicted_class].item()

        _, _, height, width = image.shape
        heatmap = torch.zeros(height, width)

        for y in range(0, height, patch_size):
            for x in range(0, width, patch_size):
                modified = image.clone()
                modified[:, :, y:y+patch_size, x:x+patch_size] = 0

                output = model(modified).softmax(dim=1)
                confidence = output[0, predicted_class].item()

                drop = original_confidence - confidence
                heatmap[y:y+patch_size, x:x+patch_size] = drop

    return heatmap.numpy(), original_confidence


if __name__ == "__main__":
    # Temporary CNN for testing only
    model = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4)
    )

    image = torch.rand(1, 1, 28, 28)

    heatmap, confidence = occlusion_test(model, image)

    print("Original confidence:", round(confidence, 4))
    print("Occlusion heatmap shape:", heatmap.shape)

    plt.imshow(heatmap, cmap="coolwarm")
    plt.colorbar(label="Confidence drop")
    plt.title("Occlusion Test")
    plt.show()
