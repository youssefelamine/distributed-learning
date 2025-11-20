import torch
import torch.nn as nn
import torch.nn.functional as F




class Net(nn.Module):
   def __init__(self):
       super(Net, self).__init__()
       # Define layers here, e.g.:
       self.conv1 = nn.Conv2d(1, 32, 3, 1)
       self.fc1 = nn.Linear(5408, 128)
       self.fc2 = nn.Linear(128, 10)


   def forward(self, x):
       x = self.conv1(x)
       x = F.relu(x)
       x = F.max_pool2d(x, 2)
       x = torch.flatten(x, 1)
       x = self.fc1(x)
       x = F.relu(x)
       x = self.fc2(x)
       return x


class CustomFashionModel(nn.Module):
   def __init__(self):
       super(CustomFashionModel, self).__init__()
       self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
       self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
       self.fc1 = nn.Linear(64 * 28 * 28, 128)
       self.fc2 = nn.Linear(128, 10)


   def forward(self, x):
       x = F.relu(self.conv1(x))
       x = F.relu(self.conv2(x))
       x = torch.flatten(x, start_dim=1)
       x = F.relu(self.fc1(x))
       x = self.fc2(x)
       return x


   def train_epoch(self, train_loader, criterion, optimizer, device):
       self.train()
       total_loss, correct = 0, 0
       for data, target in train_loader:
           data, target = data.to(device), target.to(device)
           optimizer.zero_grad()
           output = self(data)
           loss = criterion(output, target)
           loss.backward()
           optimizer.step()
           total_loss += loss.item()
           correct += (output.argmax(dim=1) == target).sum().item()
      
       return total_loss / len(train_loader), correct / len(train_loader.dataset)


   def test_epoch(self, test_loader, criterion, device):
       self.eval()
       total_loss, correct = 0, 0
       with torch.no_grad():
           for data, target in test_loader:
               data, target = data.to(device), target.to(device)
               output = self(data)
               loss = criterion(output, target)
               total_loss += loss.item()
               correct += (output.argmax(dim=1) == target).sum().item()
      
       return total_loss / len(test_loader), correct / len(test_loader.dataset)


   def get_model_parameters(self):
       return [param.cpu().detach().numpy() for param in self.parameters()]


   def set_model_parameters(self, parameters):
       for param, new_param in zip(self.parameters(), parameters):
           param.data = torch.tensor(new_param).to(param.device)
