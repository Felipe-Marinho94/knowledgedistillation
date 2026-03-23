'''Playground para a realização de Knowledge Distillation
utilzando diversas Loss Functions
Fonte: Documentação oficial do Pytorch - https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html'''

#----------------------------------------
# Carregando alguns pacotes relevantes
#----------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms

#--------------------------------------------
# Definindo configurações de acelerador
#--------------------------------------------
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'

#--------------------------------------------
# Carregamento e transformação dos dados
#--------------------------------------------
transforms_cifar = transforms.Compose([transforms.ToTensor(),
                      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                      ])

# Carregamento dos dados
train_dataset = datasets.CIFAR10('./data', train=True, download=True,
                         transform=transforms_cifar)
test_dataset = datasets.CIFAR10('./data', train=False, download=True,
                                 transform=transforms_cifar)

num_images_to_keep = 2000
train_dataset = Subset(train_dataset, range(min(num_images_to_keep, 50_000)))
test_dataset = Subset(test_dataset, range(min(num_images_to_keep, 10_000)))

# Desenvolvimento dos DataLoaders
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

#--------------------------------------------
# Classe para o Teacher Model
#--------------------------------------------
class DeepNN(nn.Module):
    def __init__(self, num_classes=10):
        super(DeepNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

#torch.manual_seed(42)
teacher = DeepNN().to(device)
print(teacher)

#--------------------------------------------
# Classe para o Student Model
#--------------------------------------------
class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

#torch.manual_seed(42)
student = LightNN().to(device)
print(student)

#--------------------------------------------
# Funções de Treino e Teste
#--------------------------------------------
def train(model: nn.Module,
          train_loader: DataLoader,
          epochs: int,
          learning_rate: float,
          device: str)-> None:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = learning_rate)

    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

def test(model: nn.Module,
         test_loader: DataLoader,
         device: str)-> None:
    model.to(device)
    model.eval()

    correct: int = 0
    total: int = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
        
    accuracy = 100 * correct / total
    print(f'Acurácia do modelo no conjunto de teste: {accuracy:.2f}%')
    return accuracy

#--------------------------------------------
# Avaliação
#--------------------------------------------
# Teacher
train(teacher, train_loader, epochs=10, learning_rate=0.001, device=device)
test_accuracy_teacher =  test(teacher, test_loader, device)

# Student
train(student, train_loader, epochs=10, learning_rate=0.001, device=device)
test_accuracy_student =  test(student, test_loader, device)

# Total de parâmetros
total_params_teacher = "{:,}".format(sum(p.numel() for p in teacher.parameters()))
print(f"Número de parâmetros da rede Teacher: {total_params_teacher}")

total_params_student = "{:,}".format(sum(p.numel() for p in student.parameters()))
print(f"Número de parâmetros da rede Student: {total_params_student}")


#--------------------------------------------
# Realizando Knowledge Distillation - 
# Utilizando a estratégia Response-Based
#--------------------------------------------
# Definindo um novo estudante
torch.manual_seed(42)
student_kd = LightNN().to(device)
print(student_kd)

# Definindo o Knowledge Distillation Loss Function
def train_knowledge_distillation(
        teacher: nn.Module,
        student: nn.Module,
        train_loader: DataLoader,
        epochs: int,
        learning_rate: float,
        soft_target_loss_weight: torch.Tensor,
        ce_loss_weight: torch.Tensor,
        device: str,
        temperature: float = 4.0
)-> None:
    ce_loss = nn.CrossEntropyLoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)

    teacher.eval()
    student.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()

            # Forward pass do teacher model
            with torch.no_grad():
                teacher_outputs = teacher(data)

            # Forward pass do student model
            student_outputs = student(data)

            # Calculando as losses
            soft_targets = nn.functional.softmax(teacher_outputs / temperature, dim=1)
            soft_prob = nn.functional.log_softmax(student_outputs / temperature, dim=1)

            # Calculando os soft targets loss
            soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size()[0] * (temperature**2)

            # Calculando o cross entropy loss
            label_loss = ce_loss(student_outputs, target)

            # Combinação convexa entre as duas losses
            loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# Aplicando o KD para o Student Model
train_knowledge_distillation(
    teacher=teacher,
    student=student_kd,
    train_loader=train_loader,
    epochs=10,
    learning_rate=0.001,
    soft_target_loss_weight=0.25,
    ce_loss_weight=0.75,
    device=device,
    temperature=4.0,
)

test_accuracy_student_ce_and_kd = test(student_kd, test_loader, device)

print(f"Acurácia do Teacher: {test_accuracy_teacher:.2f}%")
print(f"Acurácia do Student: {test_accuracy_student:.2f}%")
print(f"Acurácia do Student com KD: {test_accuracy_student_ce_and_kd:.2f}%")


#--------------------------------------------
# Realizando Knowledge Distillation -
# Utilizando a estratégia Features-Based
#--------------------------------------------
# Modelo Teacher Modificado
class ModifiedTeacherCosine(nn.Module):
    def __init__(self, num_classes=10):
        super(ModifiedTeacherCosine, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)

        )
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        flattened_conv_output = torch.flatten(x, 1)
        x = self.classifier(flattened_conv_output)
        flattened_conv_output_after_pooling = torch.nn.functional.avg_pool1d(flattened_conv_output, 2)
        return x, flattened_conv_output_after_pooling

modified_teacher = ModifiedTeacherCosine().to(device)
print(modified_teacher)


# Modelo Student Modificado
class ModifiedStudentCosine(nn.Module):
    def __init__(self, num_classes = 10):
        super(ModifiedStudentCosine, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        flattened_conv_output = torch.flatten(x, 1)
        x = self.classifier(flattened_conv_output)
        return x, flattened_conv_output

modified_student = ModifiedStudentCosine().to(device)
print(modified_student)

# Carregando os pesos do modelo treinado
modified_teacher.load_state_dict(teacher.state_dict())

#--------------------------------------------
# Avaliando a compatibilidade das dimensões
#--------------------------------------------
sample_input = torch.randn(128, 3, 32, 32).to(device)

# Passando pelo modelo student
logits, hidden_representation = modified_student(sample_input)
print("shape dos logits students:", logits.shape) # batch_size x total_classes
print("shape das hidden representations students:", hidden_representation.shape) # batch_size x features

# Passando pelo modelo teacher
logits, hidden_representation = modified_teacher(sample_input)
print("shape dos logits students:", logits.shape) # batch_size x total_classes
print("shape das hidden representations students:", hidden_representation.shape) # batch_size x features

#--------------------------------------------
# Adaptando a função de treinamento
#--------------------------------------------
def train_cosine_loss(teacher: nn.Module,
                      student: nn.Module,
                      train_loader: DataLoader,
                      epochs: int,
                      learning_rate: float,
                      hidden_representation_loss_weight: float,
                      ce_loss_weight: float,
                      device: str)-> None:
    ce_loss = nn.CrossEntropyLoss()
    cosine_loss = nn.CosineEmbeddingLoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)

    teacher.to(device)
    student.to(device)
    teacher.eval()
    student.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)

            optimizer.zero_grad()

            # Forward pass através do teacher model
            with torch.no_grad():
                _, teacher_hidden_representation = teacher(data)
            
            # Forward pass através do student model
            student_logits, student_hidden_representation = student(data)

            # Calculando da cosine loss
            representation_loss = cosine_loss(student_hidden_representation,
                                              teacher_hidden_representation,
                                              target = torch.ones(data.size(0)).to(device))

            # Calculando as losses
            label_loss = ce_loss(student_logits, targets)

            # Ponderação das losses
            loss = hidden_representation_loss_weight * representation_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")


#--------------------------------------------
# Adaptando a função de teste
#--------------------------------------------
def test_multiple_outputs(model: nn.Module,
                          test_loader: DataLoader,
                          device: str)-> None:
    model.to(device)
    model.eval()
    correct: int = 0
    total: int = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs, _ = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    print(f"Acurácia de Teste: {accuracy:.2f}%")
    return accuracy

#--------------------------------------------
# Avaliação
#--------------------------------------------
train_cosine_loss(
    teacher=modified_teacher,
    student=modified_student,
    train_loader=train_loader,
    epochs=10,
    learning_rate=10e-3,
    hidden_representation_loss_weight=0.25,
    ce_loss_weight=0.75,
    device=device)

test_accuracy_modified_student_ce_and_cosine_loss = test_multiple_outputs(
    modified_student, test_loader, device)

print(f"Acurácia do Teacher: {test_accuracy_teacher:.2f}%")
print(f"Acurácia do Student: {test_accuracy_student:.2f}%")
print(f"Acurácia do Student com KD: {test_accuracy_student_ce_and_kd:.2f}%")
print(f"Acurácia do Student com Cosine Loss: {test_accuracy_modified_student_ce_and_cosine_loss:.2f}%")

#--------------------------------------------
# Regressor para match entre features map
#--------------------------------------------
convolutional_fe_output_student = student.features(sample_input)
convolutional_fe_output_teacher = teacher.features(sample_input)

print("Shape do feature extractor do student:", convolutional_fe_output_student.shape)
print("Shape do feature extractor do teacher:", convolutional_fe_output_teacher.shape)

class ModifiedTeacherRegressor(nn.Module):
    def __init__(self, num_classes = 10):
        super(ModifiedTeacherRegressor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        conv_feature_map = x
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x, conv_feature_map


modified_teacher_regressor = ModifiedTeacherRegressor().to(device)
modified_teacher_regressor.load_state_dict(teacher.state_dict())
print(modified_teacher_regressor)

class ModifiedStudentRegressor(nn.Module):
    def __init__(self, num_classes = 10):
        super(ModifiedStudentRegressor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Incluindo um regressor para fazer match entre os feature maps
        self.regressor = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        regressor_output = self.regressor(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x, regressor_output

modified_student_regressor = ModifiedStudentRegressor().to(device)
print(modified_student_regressor)

#--------------------------------------------
# Treinamento e Validação
#--------------------------------------------
def train_mse_loss(teacher: nn.Module,
                   student: nn.Module,
                   train_loader: DataLoader,
                   epochs: int,
                   learning_rate: float,
                   feature_map_weight: float,
                   ce_loss_weight: float,
                   device: str)-> None:
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)

    teacher.to(device)
    student.to(device)
    teacher.eval()
    student.train()

    for epoch in range(epochs):
        total_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()

            with torch.no_grad():
                _, teacher_feature_map = teacher(inputs)
            
            # Passo de forward
            students_logits, regressor_feature_map = student(inputs)

            # Calculando as losses
            hidden_rep_loss = mse_loss(regressor_feature_map, teacher_feature_map)
            label_loss = ce_loss(students_logits, targets)

            # Calculando a loss total
            loss = feature_map_weight * hidden_rep_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Época {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

train_mse_loss(teacher = modified_teacher_regressor,
               student = modified_student_regressor,
               train_loader = train_loader,
               epochs = 10,
               learning_rate = 10e-3,
               feature_map_weight = 0.25,
               ce_loss_weight = 0.75,
               device = device)

test_accuracy_modified_student_ce_and_mse_loss = test_multiple_outputs(modified_student_regressor, 
                                                                       test_loader=test_loader,
                                                                       device=device)

print(f"Acurácia do Teacher: {test_accuracy_teacher:.2f}%")
print(f"Acurácia do Student: {test_accuracy_student:.2f}%")
print(f"Acurácia do Student com KD: {test_accuracy_student_ce_and_kd:.2f}%")
print(f"Acurácia do Student com Cosine Loss: {test_accuracy_modified_student_ce_and_cosine_loss:.2f}%")
print(f"Acurácia do Student com regrssor: {test_accuracy_modified_student_ce_and_mse_loss:.2f}%")