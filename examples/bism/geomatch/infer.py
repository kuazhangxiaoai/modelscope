from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

task = Tasks.sentence_similarity
model = '/media/yanggang/847C02507C023D84/python_workspace/modelscope/run/output'
inputs = ('北京市通州区宋庄镇宋庄村6幢01层116号', '北京市通州区宋庄镇宋庄村')
# v1.2.0和v1.1.2均可尝试使用
pipeline_ins = pipeline(
    task=task, model=model, model_revision='v1.2.0')
print(pipeline_ins(input=inputs))