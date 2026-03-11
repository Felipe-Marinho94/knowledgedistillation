'''Script para classes de carregamento de
bases de dados de diferentes formatos.'''

#------------------------------------------
# Importando pacotes relevantes
#------------------------------------------
# Type hints
from typing import Any

# Carregamento de bases de dados
import pandas as pd
from datasets import load_dataset

# Carregamento via pyspark
from pyspark.sql import SparkSession

# Abstração
from contracts.base import DataLoader, DataSourceConfig


# Classe para carregamento de dados via pandas
class PandasDataLoader(DataLoader):
    """Classe para encapsular o carregamento de dados via pandas."""
    def load_data(self, 
                  config: DataSourceConfig) -> pd.DataFrame:
        return pd.read_csv(config.path, **config.storage_options if config.storage_options else {})
    

# Classe para carregamento de dados via datasets
class DatasetsDataLoader(DataLoader):
    """Classe para encapsular o carregamento de dados via datasets."""
    def load_data(self, 
                  config: DataSourceConfig) -> Any:
        return load_dataset(config.path)


# Classe para carregamento de bases de dados via pyspark
class SparkDataLoader(DataLoader):
    """Classe para encapsular o carregamento de dados via pyspark."""
    def load_data(self, 
                  config: DataSourceConfig) -> Any:
        spark = SparkSession.builder.appName("DataLoader").getOrCreate()

        if config.storage_options:
            for key, value in config.storage_options.items():
                spark.conf.set(key, value)

        return spark.read.csv(config.path, header=True,
                              inferSchema=True, **config.storage_options if config.storage_options else {})