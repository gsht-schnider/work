Models implemented:
本文采用较为经典的CNN-LSTM混合模型对时间序列数据进行预测。其中CNN神经网络模型是一种专门为处理网格结构数据设计的深度学习模型，核心是通过卷积操作提取数据的局部特征，再通过池化降维减少计算量。LSTM长短期记忆网络是一种专门为处理序列结构数据、解决传统循环神经网络（RNN）长期依赖问题而设计的深度学习模型。在本项目的混合模型架构中，CNN-LSTM混合模型通过前后端模块的协同工作，实现了局部特征提取与长期时序建模的有机结合，充分发挥了两类模型的优势，为提升预测精度提供了架构支撑。

Panama dataset.csv为本实验所选用的数据集，该数据来自Panama某地区居民用电量数据，数据集的来源为 https://www.iea.org/data-and-statistics/data-tools/energy-statistics-data-browser.
CNN-LSTM.py为数据集的训练代码.

Reproduce:

# requirements.txt
tensorflow==2.10.0
numpy==1.23.5
pandas==1.5.2
scikit-learn==1.2.0
matplotlib==3.6.2

安装依赖：pip install -r requirements.txt，通过该命令能够快速安装项目所需的所有依赖库，确保开发环境的一致性，避免因库版本不兼容导致的程序运行错误。
准备数据：将Panama dataset.csv放在data目录，按照指定的目录结构存放数据集，能够确保程序能够正确读取数据，避免因文件路径错误导致的程序异常。
运行训练：python CNN-LSTM.py，执行该命令后，程序将自动完成数据预处理、模型训练、性能评估等一系列操作，输出模型的评估指标和可视化结果，整个过程无需人工干预，便于快速复现实验结果。