
# Tire Damage Classification

Proyecto de clasificación de llantas dañadas usando Deep Learning.

## 1 Instalación

pip install -r requirements.txt

## 2 Configurar credenciales de Kaggle

Abre el archivo configs/kaggle_template.yaml y completa tus credenciales de Kaggle en las variables indicadas.

Busca las siguientes claves:

username: "TU_USUARIO" key: "TU_API_KEY


## 3 Ejecución
El archivo principal del proyecto es main.py.

Las configuraciones del modelo se encuentran dentro de la carpeta configs/. Cada archivo YAML define una configuración distinta del modelo.

Para ejecutar el proyecto, pasa el archivo de configuración mediante el parámetro --config:

python main.py --config configs/cnn_baseline_1.yaml

Ejemplos:

python main.py --config configs/resnet_baseline.yaml
python main.py --config configs/resnet_aug.yaml 
python main.py --config configs/resnet_balance.yaml 
python main.py --config configs/resnet_balance_aug.yaml

Si trabajas en Google Colab o Jupyter Notebook, puedes ejecutarlo usando:

!python main.py --config configs/cnn_baseline_1.yaml

Cada archivo YAML ejecuta una configuración diferente para entrenar un modelo. el mejor modelo es resnet_aug.yaml luego el main cuando se ejecute descarga el dataset prepara el dataset y entrena un modelo ycrea una carpeta con el nombre del experimento en la carpeta outpus
