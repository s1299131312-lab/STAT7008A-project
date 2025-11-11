修正了运行了定位模块，再运行分类就会报错的问题（grounding.py 的问题是全局使用了 CLASSIFIER_MODEL 和 CAM_EXTRACTOR，所以一旦 Visual Grounding 注册了 hook，全局模型就被修改了，再调用 Classification 就会报错。）
优化了部分ui，功能模块折叠
分类模块分类结果用条形图显示
定位结果显示带 label 以及增加热力图功能
模型运行时显示 spinner 和运行时间
报告可折叠查看（未验证）
VQA 问答历史记录（未验证）
