import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class Generator(nn.Module):
    def __init__(self, input_dim, condition_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim + condition_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            nn.Tanh()  # Assuming output in [-1,1]
        )

    def forward(self, noise, condition):
        x = torch.cat([noise, condition], dim=1)
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim, condition_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim + condition_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, data, condition):
        x = torch.cat([data, condition], dim=1)
        return self.model(x)

class ConditionalGAN:
    def __init__(self, input_dim=10, condition_dim=2, output_dim=10):
        self.generator = Generator(input_dim, condition_dim, output_dim)
        self.discriminator = Discriminator(output_dim, condition_dim)
        self.g_optimizer = optim.Adam(self.generator.parameters(), lr=0.001)
        self.d_optimizer = optim.Adam(self.discriminator.parameters(), lr=0.001)
        self.criterion = nn.BCELoss()

    def train(self, real_data, conditions, epochs=100):
        dataset = TensorDataset(real_data, conditions)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

        for epoch in range(epochs):
            for real_batch, cond_batch in dataloader:
                # Train Discriminator
                self.d_optimizer.zero_grad()
                real_labels = torch.ones(real_batch.size(0), 1)
                fake_labels = torch.zeros(real_batch.size(0), 1)

                real_output = self.discriminator(real_batch, cond_batch)
                d_loss_real = self.criterion(real_output, real_labels)

                noise = torch.randn(real_batch.size(0), 10)  # input_dim
                fake_data = self.generator(noise, cond_batch)
                fake_output = self.discriminator(fake_data.detach(), cond_batch)
                d_loss_fake = self.criterion(fake_output, fake_labels)

                d_loss = d_loss_real + d_loss_fake
                d_loss.backward()
                self.d_optimizer.step()

                # Train Generator
                self.g_optimizer.zero_grad()
                fake_output = self.discriminator(fake_data, cond_batch)
                g_loss = self.criterion(fake_output, real_labels)
                g_loss.backward()
                self.g_optimizer.step()

            if epoch % 10 == 0:
                print(f"Epoch {epoch}, D Loss: {d_loss.item()}, G Loss: {g_loss.item()}")

    def generate(self, conditions, num_samples=1):
        noise = torch.randn(num_samples, 10)
        return self.generator(noise, conditions)

# Example usage
if __name__ == "__main__":
    # Dummy data: real tail-events, conditions: catastrophe triggers and HIX
    real_data = torch.randn(1000, 10)  # Synthetic tail-events
    conditions = torch.randn(1000, 2)  # Triggers and HIX

    gan = ConditionalGAN()
    gan.train(real_data, conditions, epochs=100)

    # Generate synthetic scenario
    new_condition = torch.randn(1, 2)
    synthetic_scenario = gan.generate(new_condition)
    print(synthetic_scenario)