import matplotlib.pyplot as plt

# Example lists (fill these during training)
g_losses = []
d_losses = []

# Save these lists during training, then plot:
plt.figure()
plt.plot(g_losses, label="Generator Loss")
plt.plot(d_losses, label="Discriminator Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()
plt.title("SAT-DCGAN Training Loss")
plt.savefig("training_loss.png")
plt.close()
