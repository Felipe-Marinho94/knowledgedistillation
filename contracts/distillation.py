'''Script para o desenvolvimento de ocntratos para o 
processo de Knowledge Distilattion'''

#-------------------------------------
# Importando bibliotecas
#-------------------------------------
from abc import ABC, abstractmethod
from typing import TypeVar, Optional, Dict, Tuple
import torch

#-------------------------------------
# Implementação dos contratos
#-------------------------------------
# Tipos genéricos
Tensor = TypeVar('Tensor', bound=torch.Tensor)


class DistillationModel(ABC):
    '''Contrato para modelos de distillation'''
    
    @abstractmethod
    def foward(self,
               input_ids: Tensor,
               attention_mask: Optional[Tensor] = None)-> Dict[str, Tensor]:
            '''Forward retornando logits e hidden states'''
            ...
    
    @abstractmethod
    def get_teacher_outputs(self,
                            input_ids: Tensor,
                            attention_mask: Optional[Tensor] = None)-> Dict[str, Tensor]:
            '''Obtém ouputs do modelo teacher'''
            ...
        
    @abstractmethod
    def compute_distillation_loss(self,
                                  student_outputs: Dict[str, Tensor],
                                  teacher_outputs: Dict[str, Tensor],
                                  targets: Optional[Tensor]=None)-> Tuple[Tensor, Dict[str, float]]:
            '''Computa a loss de distillation'''
            ...