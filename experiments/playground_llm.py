'''Script para realizar o procedimento de 
Knowledge Distillation (KD) de modelos LLM'''

#-----------------------------------------------------------
# Carregando pacotes relevantes
#-----------------------------------------------------------
from typing import Any, List
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DistilBertForSequenceClassification,
    DistilBertConfig,

)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

#-----------------------------------------------------------
# Carregando os dados utilizados
#-----------------------------------------------------------
data = load_dataset("shawhin/phishing-site-classification")

#-----------------------------------------------------------
# Configurações de dispositivo
#-----------------------------------------------------------
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'

#-----------------------------------------------------------
# Carregando os modelos Teacher e Student
#-----------------------------------------------------------
# Teacher
model_path: str = "shawhin/bert-phishing-classifier_teacher"
tokenizer = AutoTokenizer.from_pretrained(model_path)
teacher = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

# Student
my_config = DistilBertConfig(n_heads=8, n_layers=4)
student_model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    config=my_config).to(device)

#-----------------------------------------------------------
# Tokenizando
#-----------------------------------------------------------
def preprocess_function(examples):
    return tokenizer(examples["text"], padding='max_langth', truncation=True)

tokenized_data = data.map(preprocess_function, batched=True)
tokenized_data.set_format(type='torch',
                          columns=['input_ids', 'attention_mask', 'labels'])

#-----------------------------------------------------------
# Avaliação do modelo
#-----------------------------------------------------------
def evaluate_model(model: nn.Module,
                   dataloader: DataLoader,
                   device: str)-> Any:
    model.eval()
    all_preds: List[Any] = []
    all_labels: List[Any] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask)
            logits = outputs.logits

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average='binary'
    )

    return accuracy, precision, recall, f1

#-----------------------------------------------------------
# Definição da Loss (Hard Targets + Soft Targets)
#-----------------------------------------------------------
def distillation_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 4.0,
        alpha: float = 0.7)-> torch.Tensor:
    '''Função de perda para KD'''
    
    # Calculando KL divergência
    soft_targets = nn.functional.softmax(teacher_logits / temperature, dim=1)
    student_soft = nn.functional.log_softmax(student_logits / temperature, dim = 1)

    distill_loss = nn.functional.kl_div(student_soft,
                                        soft_targets,
                                        reduction='batchmean') * (temperature ** 2)
    
    # Calculando a cross-entropy para os hard labels
    hard_loss = nn.CrossEntropyLoss()(student_logits, labels)

    # Calculando a loss total
    loss = alpha * distill_loss + (1 - alpha) * hard_loss

    return loss

#-----------------------------------------------------------
# Configurando o treinamento
#-----------------------------------------------------------
# hyperparâmetros
batch_size = 32
lr = 1e-4
num_epochs = 5
temperature = 2.0
alpha = 0.5

optimizer = optim.Adam(student_model.parameters(), lr=lr)

# Criando os dataloaders
dataloader = DataLoader(tokenized_data['train'],
                        batch_size=batch_size,
                        shuffle=True)

test_dataloader = DataLoader(tokenized_data['test'],
                             batch_size=batch_size)

#-----------------------------------------------------------
# Treinamento do modelo
#-----------------------------------------------------------
student_model.train()

for epoch in range(num_epochs):
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        with torch.no_grad():
            teacher_outputs = teacher(input_ids=input_ids,
                                      attention_mask=attention_mask)
            teacher_logits = teacher_outputs.logits

        student_outputs = student_model(input_ids=input_ids,
                                         attention_mask=attention_mask)
        student_logits = student_outputs.logits

        loss = distillation_loss(student_logits,
                                 teacher_logits,
                                 labels,
                                 temperature,
                                 alpha)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}')

    # Avaliando o modelo Teacher
    teacher_accuracy, teacher_precision, teacher_recall, teacher_f1 = evaluate_model(
        teacher, test_dataloader, device
    )

    print(f"Teacher (test) - Accuracy: {teacher_accuracy:.4f}, Precision: {teacher_precision:.4f}, Recall: {teacher_recall:.4f}, F1 Score: {teacher_f1:.4f}")
    
    # Avaliando o modelo student
    student_accuracy, student_precision, student_recall, student_f1 = evaluate_model(
        student_model, test_dataloader, device
    )

    print(f"Student (test) - Accuracy: {student_accuracy:.4f}, Precision: {student_precision:.4f}, Recall: {student_recall:.4f}, F1 Score: {student_f1:.4f}")
    print("\n")

    student_model.train()

#-----------------------------------------------------------
# Validando o modelo
#-----------------------------------------------------------
validation_dataloader = DataLoader(tokenized_data['validation'], batch_size = 8)

# Avalizando o modelo teacher
# Avaliando o modelo Teacher
teacher_accuracy, teacher_precision, teacher_recall, teacher_f1 = evaluate_model(
    teacher, validation_dataloader, device
)

print(f"Teacher (validation) - Accuracy: {teacher_accuracy:.4f}, Precision: {teacher_precision:.4f}, Recall: {teacher_recall:.4f}, F1 Score: {teacher_f1:.4f}")

# Avaliando o modelo student
student_accuracy, student_precision, student_recall, student_f1 = evaluate_model(
    student_model, validation_dataloader, device
)
