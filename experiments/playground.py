'''Script para implementação de um exemplo simples
sobre Knowledge Distillation utilizando pytorch'''

#--------------------------------------------
# Importando pacotes relevantes
#--------------------------------------------
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

#--------------------------------------------
# Definindo configurações de acelerador
#--------------------------------------------
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'

#--------------------------------------------
# Definindo o Teacher Model
#--------------------------------------------
class TeacherNet(nn.Module):
    def __init__(self):
        super(TeacherNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

teacher = TeacherNet().to(device)
print(teacher)

#--------------------------------------------
# Definindo o Student Model
#--------------------------------------------
class StudentNet(nn.Module):
    def __init__(self,):
        super(StudentNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.fc1 = nn.Linear(4608, 64)
        self.fc2 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

student = StudentNet().to(device)
print(student)

#--------------------------------------------
# Construção do Loss Function
#--------------------------------------------
class DistillationLoss(nn.Module):
    def __init__(self,
                 teacher_model: TeacherNet,
                 temperature: float = 2.0,
                 alpha: float = 0.5):
        super(DistillationLoss, self).__init__()
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss() # Hard Label Loss
        self.kl_loss = nn.KLDivLoss(reduction='batchmean') # Distillation loss

    def forward(self, 
                student_logits: torch.Tensor,
                labels: torch.Tensor,
                teacher_logits: torch.Tensor = None):
        
        # Cross-entropy com os targets
        ce_loss = self.ce_loss(student_logits, labels)

        # Divergência KL Loss entre o teacher e student predições
        student_soft = torch.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = torch.softmax(teacher_logits / self.temperature, dim=1)
        distill_loss = self.kl_loss(student_soft, teacher_soft) * (self.temperature ** 2)

        # Combinação convexa entre as losses
        return self.alpha * ce_loss + (1 - self.alpha) * distill_loss
    
#--------------------------------------------
# Treinamento do Teacher Model
#--------------------------------------------
# Hiperparâmetros 
batch_size = 64
learning_rate = 0.001
epochs = 10

# Carregamento dos dados
transform = transforms.Compose([transforms.ToTensor(),
                      transforms.Normalize((0.1307,), (0.3081,))])

train_dataset = datasets.MNIST('./data', train=True, download=True,
                         transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Definição do otimizador
optimizer_teacher = optim.Adam(teacher.parameters(), lr=learning_rate)

def train_teacher(model: TeacherNet,
                  loader: DataLoader,
                  optimizer: optim):
    model.train()
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0.0
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer_teacher.step()
            total_loss += loss.item()
        print(f"Época {epoch+1}, Perda: {total_loss/len(loader):.4f}")

train_teacher(teacher, train_loader, optimizer_teacher)

#--------------------------------------------
# Treinamento do Student Model
#--------------------------------------------
# Definindo o otimizador
optimizer_student = optim.Adam(student.parameters(), lr=learning_rate)

def train_student(teacher_model: TeacherNet,
                  student_model: StudentNet,
                  loader: DataLoader,
                  optimizer: optim,
                  temperature: float = 2.0,
                  alpha: float = 0.5):
    teacher_model.eval()
    student_model.train()
    criterion = DistillationLoss(teacher_model, temperature, alpha)

    for epoch in range(epochs):
        total_loss = 0.0
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            
            # Forward através do teacher model
            with torch.no_grad():
                teacher_logits = teacher_model(data)
            
            # Forward através do student model
            student_logits = student_model(data)

            # Cálculo da loss de distillation
            loss = criterion(student_logits, target, teacher_logits)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Época {epoch+1}, Perda: {total_loss/len(loader):.4f}")

train_student(teacher, student, train_loader, optimizer_student)