
import numpy as np

# -------------------------------
# Activation Functions
# -------------------------------
def tanh(x):
    return np.tanh(x)

def tanh_derivative(a):
    # derivative using activated value
    return 1 - a**2

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# -------------------------------
# Main Training Function
# -------------------------------
def train_model():
    np.random.seed(42)

    # Network architecture
    input_size = 3
    hidden1_size = 5
    hidden2_size = 4
    output_size = 1

    # Initialize weights and biases
    W1 = np.random.randn(input_size, hidden1_size)
    b1 = np.zeros((1, hidden1_size))

    W2 = np.random.randn(hidden1_size, hidden2_size)
    b2 = np.zeros((1, hidden2_size))

    W3 = np.random.randn(hidden2_size, output_size)
    b3 = np.zeros((1, output_size))

    # XOR-like dataset
    X = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 1]
    ])

    y = np.array([[0], [1], [1], [0]])

    # Hyperparameters
    learning_rate = 0.1
    epochs = 20000

    # -------------------------------
    # Training Loop
    # -------------------------------
    for epoch in range(epochs):

        # Forward Propagation
        z1 = np.dot(X, W1) + b1
        a1 = tanh(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = tanh(z2)

        z3 = np.dot(a2, W3) + b3
        output = sigmoid(z3)

        # Loss (Binary Cross Entropy)
        loss = -np.mean(
            y * np.log(output + 1e-8) +
            (1 - y) * np.log(1 - output + 1e-8)
        )

        # Backpropagation
        d_output = output - y

        dW3 = np.dot(a2.T, d_output)
        db3 = np.sum(d_output, axis=0, keepdims=True)

        d_a2 = np.dot(d_output, W3.T)
        d_z2 = d_a2 * tanh_derivative(a2)

        dW2 = np.dot(a1.T, d_z2)
        db2 = np.sum(d_z2, axis=0, keepdims=True)

        d_a1 = np.dot(d_z2, W2.T)
        d_z1 = d_a1 * tanh_derivative(a1)

        dW1 = np.dot(X.T, d_z1)
        db1 = np.sum(d_z1, axis=0, keepdims=True)

        # Update weights
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        W3 -= learning_rate * dW3
        b3 -= learning_rate * db3

        # Print loss every 1000 epochs
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    # -------------------------------
    # Final Output
    # -------------------------------
    print("\nFinal Output:")
    print(output)

    predictions = (output > 0.5).astype(int)

    print("\nPredicted Labels:")
    print(predictions)


# -------------------------------
# Run Script
# -------------------------------
if __name__ == "__main__":
    train_model()
