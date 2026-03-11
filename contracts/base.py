'''Scripts para o desenvolvimento de classes abstratas como contratos'''

#------------------------------------------
# Importando pacotes relevantes
#------------------------------------------
from abc import ABC, abstractmethod
from typing import TypeVar, Optional, Dict, Any
from dataclasses import dataclass

#------------------------------------------
# Classes abstratas
#------------------------------------------
# tipos genéricos
Data = TypeVar('Data')
Output = TypeVar('Output') 

class Model(ABC):
    '''Classe abstrata para modelos'''
    
    @abstractmethod
    def fit(self, data: Data)-> Output:...

    @abstractmethod
    def predict(self, data: Data)-> Output:...

    @abstractmethod
    def save(self, path: str, name: str)-> None: ...

    @abstractmethod
    def load(self, path: str, name: str)-> None:...

class Evaluator(ABC):
    '''Contrato para avliação de modelos'''

    @abstractmethod
    def evaluate(self, model: Model, data: Data)-> Output:...

    
@dataclass
class DataSourceConfig:
    '''Contrato para configuração de fontes de dados'''
    path: str
    storage_options: Optional[Dict[str, Any]] = None

class DataLoader(ABC):
    '''Contrato para os métodos de carregamento
    de dados de fontes diversas'''

    @abstractmethod
    def load_data(self, config: DataSourceConfig)-> Data:...

