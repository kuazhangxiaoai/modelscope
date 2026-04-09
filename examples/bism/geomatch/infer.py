from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

task = Tasks.sentence_similarity
model = '/media/yanggang/847C02507C023D84/python_workspace/modelscope/run/output'
inputs = ('北京市东城区金鱼池中街1号院1号楼1单元622室', '北京市海淀区一号院1号楼')
# v1.2.0和v1.1.2均可尝试使用
pipeline_ins = pipeline(
    task=task, model=model, model_revision='v1.2.0')
results = pipeline_ins(inputs)
print(pipeline_ins(input=inputs))