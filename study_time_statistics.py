"""
Week 02 - Mathematics & Statistics for Machine Learning
Study-time Statistics mini-lab.

Run:
    pip install -r requirements.txt
    python study_time_statistics.py
"""

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Eight paired observations (self-created realistic sample)
# ------------------------------------------------------------
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

print("=" * 65)
print("WEEK 02: STUDY-TIME STATISTICS")
print("=" * 65)
print("\n1. INPUT DATA")
print("Study hours:", study_hours)
print("Quiz marks: ", quiz_marks)

# ------------------------------------------------------------
# 2. Descriptive statistics
# ------------------------------------------------------------
print("\n2. DESCRIPTIVE STATISTICS")
print(f"Mean study hours:              {np.mean(study_hours):.4f}")
print(f"Median study hours:            {np.median(study_hours):.4f}")
print(f"Population variance (ddof=0):  {np.var(study_hours, ddof=0):.4f}")
print(f"Sample variance (ddof=1):      {np.var(study_hours, ddof=1):.4f}")
print(f"Population std deviation:      {np.std(study_hours, ddof=0):.4f}")
print(f"Sample std deviation:          {np.std(study_hours, ddof=1):.4f}")

# ------------------------------------------------------------
# 3. Dot product, covariance and correlation
# ------------------------------------------------------------
print("\n3. DOT PRODUCT, COVARIANCE AND CORRELATION")
vector_a = np.array([1, 2, 3])
vector_b = np.array([4, 5, 6])
print("Vector A:", vector_a)
print("Vector B:", vector_b)
print("Dot product A.B:", np.dot(vector_a, vector_b))

cov_matrix = np.cov(study_hours, quiz_marks, ddof=1)
correlation = np.corrcoef(study_hours, quiz_marks)[0, 1]
print(f"Sample covariance (study hours, marks): {cov_matrix[0, 1]:.4f}")
print(f"Pearson correlation:                    {correlation:.4f}")

# ------------------------------------------------------------
# 4. Outlier test: replace 5.0 study hours with 25.0
# ------------------------------------------------------------
print("\n4. OUTLIER TEST")
outlier_hours = study_hours.copy()
outlier_hours[-1] = 25.0
print("Original data:       ", study_hours)
print("Data with outlier:   ", outlier_hours)
print(f"Original mean:        {np.mean(study_hours):.4f}")
print(f"Mean with outlier:    {np.mean(outlier_hours):.4f}")
print(f"Original median:      {np.median(study_hours):.4f}")
print(f"Median with outlier:  {np.median(outlier_hours):.4f}")
print(f"Original population variance: {np.var(study_hours):.4f}")
print(f"Variance with outlier:        {np.var(outlier_hours):.4f}")

# ------------------------------------------------------------
# 5. Constant-vector test and safe correlation handling
# ------------------------------------------------------------
print("\n5. CONSTANT-VECTOR TEST")
constant_vector = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
constant_std = np.std(constant_vector)
print("Constant vector:", constant_vector)
print(f"Mean: {np.mean(constant_vector):.4f}")
print(f"Population variance: {np.var(constant_vector):.4f}")
print(f"Standard deviation: {constant_std:.4f}")

if constant_std == 0:
    print("Correlation is undefined: standard deviation is zero.")
else:
    print("Correlation:", np.corrcoef(constant_vector, quiz_marks)[0, 1])

# ------------------------------------------------------------
# 6. Gradient descent: fit y = w*x + b
# Standardize x and y so both learning rates can be compared
# on a stable numerical scale.
# ------------------------------------------------------------
print("\n6. GRADIENT DESCENT COMPARISON")
x = (study_hours - np.mean(study_hours)) / np.std(study_hours)
y = (quiz_marks - np.mean(quiz_marks)) / np.std(quiz_marks)

def gradient_descent(x_values, y_values, learning_rate, iterations=300):
    """Minimize mean squared error for y_hat = w*x + b."""
    w, b = 0.0, 0.0
    losses = []
    n = len(x_values)

    for _ in range(iterations):
        predictions = w * x_values + b
        errors = predictions - y_values
        loss = np.mean(errors ** 2)
        losses.append(loss)

        dw = (2 / n) * np.sum(errors * x_values)
        db = (2 / n) * np.sum(errors)
        w -= learning_rate * dw
        b -= learning_rate * db

    # Record final loss after the last parameter update.
    final_predictions = w * x_values + b
    final_loss = np.mean((final_predictions - y_values) ** 2)
    losses.append(final_loss)
    return w, b, losses

learning_rates = [0.01, 0.1]
loss_results = {}

for rate in learning_rates:
    w, b, losses = gradient_descent(x, y, rate)
    loss_results[rate] = losses
    print(f"Learning rate {rate}:")
    print(f"  Final weight: {w:.6f}")
    print(f"  Final bias:   {b:.6f}")
    print(f"  Initial loss: {losses[0]:.6f}")
    print(f"  Final loss:   {losses[-1]:.6f}")

# ------------------------------------------------------------
# 7. Plot loss against iteration
# ------------------------------------------------------------
plt.figure(figsize=(9, 5))
for rate, losses in loss_results.items():
    plt.plot(losses, label=f"Learning rate = {rate}")
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error (MSE) loss")
plt.title("Gradient Descent: Loss vs Iteration")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("loss_comparison.png", dpi=160)
print("\nGraph saved as: loss_comparison.png")

# ------------------------------------------------------------
# 8. Short interpretation
# ------------------------------------------------------------
print("\n7. OBSERVATIONS")
print("- The mean is affected strongly by an unusually large outlier.")
print("- The median changes much less than the mean in this example.")
print("- A constant vector has zero variance and zero standard deviation.")
print("- Correlation is undefined when either variable has zero standard deviation.")
print("- Compare the final losses above: a lower loss indicates a closer fit.")
print("- Correlation describes association; it does not prove causation.")
print("\nNote: This is synthetic sample data created for the mini-lab.")
