from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

task = Tasks.token_classification
inputs = "浙江省杭州市余杭区阿里巴巴西溪园区"
model = 'weights/mgeo_geographic_elements_tagging_chinese_base'
pipeline_ins = pipeline(
    task=task, 
    model=model, 
    model_revision='master')
print(pipeline_ins(input=inputs))