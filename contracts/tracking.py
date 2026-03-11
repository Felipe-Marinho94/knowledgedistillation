'''Script para desenvolvimento de contratos
para a tarefa de tracking de experimentos'''

#--------------------------------------------
# Importando pacotes relevantes
#--------------------------------------------
from abc import ABC, abstractmethod
from typing import Dict, Optional, Any
from dataclasses import dataclass
from base import Model

#--------------------------------------------
# Implementação de contratos
#--------------------------------------------
class ExperimentTracker(ABC):
    '''Contrato para tracking de experimentos'''

    @abstractmethod
    def log_params(self,
                   params: Dict[str, float])-> None: ...

    @abstractmethod
    def log_metrics(self,
                    metrics: Dict[str, float],
                    step: Optional[int] = None)-> None: ...
    
    @abstractmethod
    def log_model(self,
                  model: Model,
                  artifact_path: str,
                  conda_env: Optional[str] = None)-> None:...
    
@dataclass
class ModelCheckpoint:
    '''Contrato para checkpoints de modelos'''
    model_path: str
    optimizer_path: Optional[str] = None
    epoch: int = 0
    step: int = 0
    best_metric: Optional[Dict[str, float]] = None
    metadata: Optional[Dict[str, Any]] = None
 