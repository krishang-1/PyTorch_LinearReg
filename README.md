---
# Linear Regression Using PyTorch

An interactive machine learning application built with PyTorch and Gradio. The project demonstrates the foundational principles of gradient descent and automatic differentiation by training a linear model to discover user-defined mathematical relationships ($Y = MX + C$) in real-time.

The application is permanently deployed and accessible as a public web application.

**Live Application URL:** https://huggingface.co/spaces/krishang-raju/LinearReg_UsingPyTorch

---

## Core Conceptual Mechanics

The architecture of this project leverages the core operational blocks of PyTorch to implement an iterative parameter optimization pipeline.

### 1. Tensor Geometry and Data Pipeline
Synthetic data is generated over a continuous domain from 0 to 1 with an incremental step size of 0.02. The feature vector $X$ is restructured into a two-dimensional column vector using `.unsqueeze(dim=1)` to meet the input constraints of PyTorch's linear layers (`[Batch_Size, Features]`). The dataset is split sequentially:
* **Training Set:** 80% of the generated data, used to calculate empirical gradients.
* **Testing Set:** 20% of the generated data, kept completely isolated from the optimizer to evaluate structural generalization.

### 2. Parameter Initialization and Optimization
The model instantiates a standard linear layer (`nn.Linear`) with one input feature and one output feature. This layer maintains two core tracking tensors:
* **Weight ($M$):** The slope/tilt parameter.
* **Bias ($C$):** The vertical offset parameter.

Both parameters are initially seeded with random values. The optimization engine uses Stochastic Gradient Descent (SGD) configured to dynamically track and update these parameters across a user-specified training duration (epochs) and learning rate ($lr$).

### 3. The 5-Step Training Loop Execution
For every epoch, the system executes an automated optimization cycle:
1. **Model State Configuration (`model.train()`):** Ensures the layer parameters are in training mode.
2. **Forward Pass Execution (`y_output = model(X_train)`):** Computes predictions based on the current mathematical parameter state.
3. **Loss Computation (`nn.L1Loss()`):** Calculates the Mean Absolute Error (MAE) by measuring the absolute spatial distance between the model's predictions and the true target values.
4. **Gradient Reset (`optimiser.zero_grad()`):** Flushes out stored historical gradients from the previous iteration to prevent mathematical accumulation.
5. **Backpropagation and Weight Adjustment:**
   * `loss.backward()` triggers PyTorch's **Autograd** engine to parse the mathematical tracking trail and calculate the exact required spatial modifications (gradients).
   * `optimiser.step()` applies those calculated gradients to nudge the Weight and Bias parameters closer to the optimal state.

### 4. Inference and Evaluation Mode
Following each training sequence, the system evaluates model performance on unseen data. The model toggles to `model.eval()`, and evaluations are enclosed within a `with torch.inference_mode():` context. 

This context completely disables the automatic gradient tracking graph, reducing system overhead, preventing accidental updates, and allowing memory-efficient evaluation of the test dataset loss.

---

## Technical Stack

* **Core Engine:** PyTorch (torch, torch.nn)
* **Visualization:** Matplotlib
* **Web UI Framework:** Gradio
* **Hosting Platform:** Hugging Face Spaces (CPU Basic Instance)

---

## Implementation Reference

The core execution wrapper used to power the web application interface:

```python
class LinearRegressionModel1(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
