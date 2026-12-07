import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None

        self.forward_hook = target_layer.register_forward_hook(
            self.save_activation
        )
        self.backward_hook = target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image, class_idx=None):
        self.model.eval()

        with torch.enable_grad():
            output = self.model(image)

            if class_idx is None:
                class_idx = output.argmax(dim=1).item()

            self.model.zero_grad()
            output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)

        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu()
        cam = cam / (cam.max() + 1e-8)

        return cam.numpy()

    def close(self):
        self.forward_hook.remove()
        self.backward_hook.remove()

if __name__ == "__main__":
    import torch.nn as nn
    import matplotlib.pyplot as plt

    # Temporary CNN for testing Grad-CAM
    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4)
    )

    # Random 28x28 grayscale image
    image = torch.rand(1, 1, 28, 28, requires_grad=True)

    cam = GradCAM(model, model[0])
    heatmap = cam.generate(image)

    print("Heatmap shape:", heatmap.shape)
    print("Heatmap generated successfully!")

    plt.imshow(image[0, 0].detach().numpy(), cmap="gray")
    plt.imshow(heatmap, cmap="jet", alpha=0.5)
    plt.title("Grad-CAM Test")
    plt.axis("off")
    plt.show()

    cam.close()
