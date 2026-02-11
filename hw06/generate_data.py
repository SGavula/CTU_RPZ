import matplotlib.pyplot as plt
import numpy as np

# Global storage for data points and labels
all_points = []
all_labels = []

# Interactive draw mode
current_label = 0  # Current group label (0 or 1)
drawing = False    # To track if the user is dragging

# Mouse event handlers
def on_press(event):
    global drawing
    if event.inaxes:  # Check if the click is inside the plot
        drawing = True
        add_point(event)

def on_release(event):
    global drawing
    drawing = False

def on_motion(event):
    if drawing and event.inaxes:  # Add points while dragging
        add_point(event)

def add_point(event):
    global current_label
    x, y = event.xdata, event.ydata
    all_points.append([x, y])
    all_labels.append(current_label)
    color = 'red' if current_label == 0 else 'blue'
    plt.scatter(x, y, c=color, s=10)
    plt.draw()  # Update the plot dynamically

# Toggle group label with keyboard
def on_key(event):
    global current_label
    if event.key == 't':  # Press 't' to toggle label
        current_label = 1 - current_label
        print(f"Switched to group {current_label}.")
    elif event.key == 's':  # Press 's' to save the data
        save_data()

def save_data():
    """Save the points and labels to a NumPy file."""
    filename = "custom_data_1.npz"
    np.savez(filename, points=np.array(all_points), labels=np.array(all_labels))
    print(f"Data saved to {filename}!")

# Set up the plot
fig, ax = plt.subplots(figsize=(1, 2))
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)
ax.set_title("Click and drag to draw points (Press 't' to toggle group, 's' to save data)")

# Connect events
fig.canvas.mpl_connect('button_press_event', on_press)
fig.canvas.mpl_connect('button_release_event', on_release)
fig.canvas.mpl_connect('motion_notify_event', on_motion)
fig.canvas.mpl_connect('key_press_event', on_key)

# Show the plot
plt.show()

# Convert to NumPy arrays after drawing
all_points = np.array(all_points)
all_labels = np.array(all_labels)

# Print the results
print("Generated Points:")
print(all_points)
print("Generated Labels:")
print(all_labels)
