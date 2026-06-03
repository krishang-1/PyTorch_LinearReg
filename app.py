import torch
from torch import nn
import matplotlib.pyplot as plt
import gradio as gr

class LinearRegressionModel1(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)

def run_gradio_app(true_weight, true_bias, lr, epochs):
    start, step, end = 0, 0.02, 1
    X = torch.arange(start, end, step).unsqueeze(dim=1)
    y = true_weight * X + true_bias

    tds = int(0.8 * len(X))
    X_train, y_train = X[:tds], y[:tds]
    X_test, y_test = X[tds:], y[tds:]

    torch.manual_seed(42)
    lrm = LinearRegressionModel1()
    loss_func = nn.L1Loss()
    optimiser = torch.optim.SGD(params=lrm.parameters(), lr=lr)

    train_loss_values = []
    test_loss_values = []
    epoch_count = []

    for epoch in range(epochs):
        lrm.train()
        y_output = lrm(X_train)
        loss = loss_func(y_output, y_train)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        lrm.eval()
        with torch.inference_mode():
            test_preds = lrm(X_test)
            current_test_loss = loss_func(test_preds, y_test.type(torch.float))
        
        if epoch % 10 == 0:
            epoch_count.append(epoch)
            train_loss_values.append(loss.item())
            test_loss_values.append(current_test_loss.item())

    learned_weight = lrm.linear_layer.weight.item()
    learned_bias = lrm.linear_layer.bias.item()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epoch_count, train_loss_values, label="Train Loss", color="blue", linewidth=2)
    ax.plot(epoch_count, test_loss_values, label="Test Loss", color="orange", linewidth=2)
    ax.set_title(f"Loss Curves (Learned: M ≈ {learned_weight:.2f}, C ≈ {learned_bias:.2f})")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    summary_text = (
        f"Target Settings: Weight = {true_weight}, Bias = {true_bias}\n"
        f"AI Learned Settings: Weight ≈ {learned_weight:.3f}, Bias ≈ {learned_bias:.3f}"
    )
    
    return fig, summary_text

demo = gr.Interface(
    fn=run_gradio_app,
    inputs=[
        gr.Slider(minimum=-2.0, maximum=2.0, step=0.1, value=0.3, label="True Weight"),
        gr.Slider(minimum=-2.0, maximum=2.0, step=0.1, value=0.9, label="True Bias"),
        gr.Slider(minimum=0.001, maximum=0.2, step=0.005, value=0.01, label="Learning Rate"),
        gr.Slider(minimum=10, maximum=500, step=10, value=300, label="Epochs")
    ],
    outputs=[
        gr.Plot(label="Loss Convergence Curve"),
        gr.Textbox(label="Model Comparison Results")
    ],
    live=True
)

demo.launch()