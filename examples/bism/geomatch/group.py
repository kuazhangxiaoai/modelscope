from geopandas import GeoDataFrame

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import pandas as pd
import geopandas as gdp
import multiprocessing as mp
import os

task = Tasks.sentence_similarity
model = '/media/yanggang/847C02507C023D84/python_workspace/modelscope/run/output'
inputs = ('北京市昌平县崔村镇', '北京市昌平区崔村镇')
# v1.2.0和v1.1.2均可尝试使用
pipeline_ins = pipeline(
    task=task, model=model, model_revision='v1.2.0')
#results = pipeline_ins(inputs)
#print(pipeline_ins(input=inputs))
num_worker = 4
addressField = "address"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

shp_file = "/media/yanggang/847C02507C023D84/python_workspace/modelscope/data/groupby/resource/schy_0318_all_海淀区.shp"
output_file = "/media/yanggang/847C02507C023D84/python_workspace/modelscope/data/groupby/grouped/schy_0318_all_海淀区.shp"

source_dir = "/media/yanggang/847C02507C023D84/python_workspace/modelscope/data/groupby/resource/"
save_dir = "/media/yanggang/847C02507C023D84/python_workspace/modelscope/data/groupby/grouped"

def GetFileFromThisRootDir(dir,ext = None):
  allfiles = []
  needExtFilter = (ext != None)
  for root,dirs,files in os.walk(dir):
    for filespath in files:
      filepath = os.path.join(root, filespath)
      extension = os.path.splitext(filepath)[1][1:]
      if needExtFilter and extension in ext:
        allfiles.append(filepath)
      elif not needExtFilter:
        allfiles.append(filepath)
  return allfiles

def get_main_name(filename):
    return filename.split(os.sep)[-1].split('.')[0]

def match(addressA: str, addressB: str):
    addressA = ' ' if pd.isna(addressA) else addressA
    addressB = ' ' if pd.isna(addressB) else addressB
    inputs = (addressA, addressB)
    results = pipeline_ins(inputs)
    max_score_index = results['scores'].index(max(results['scores']))
    label = results['labels'][max_score_index]
    result_obj = {"labels": label}
    for score, label in zip(results['scores'], results['labels']):
        result_obj[label] = score
    return result_obj

def process(shp_file):
    """
    读取Shapefile文件
    """
    print(f"{shp_file} doing")
    gdf = gdp.read_file(shp_file)
    i = 0
    gdf['groupnum'] = 0
    gdf['groupaddr'] = ''
    gdf['groupname'] = ''
    processed = []
    while(i<len(gdf)):
        if gdf.at[i, "groupnum"] < 1 and (i not in processed):
            gdf.at[i, "groupnum"] = 1
            addressA = gdf.at[i, addressField]
            gdf.loc[i, "groupaddr"] = addressA
            count = 1
            gdf.at[i, 'groupname'] = gdf.at[i, 'name']
            seltects = gdf[gdf["groupnum"] < 1].copy()
            for j, row in seltects.iterrows():
                addressB = gdf.at[j, addressField]
                mr = match(addressA, addressB)
                if mr['labels'] == 'exact_match':
                    gdf.at[j, "groupaddr"] = addressA
                    gdf.at[j, "groupname"] = gdf.at[i, "groupname"]
                    gdf.at[j, "groupnum"] = count
                    count += 1

                    #gdf[j, "groupaddr"] = seltects["groupaddr"]
                    #gdf[seltects.index, "groupname"] = seltects["groupname"]
                    #gdf[seltects.index, "groupnum"] = seltects["groupnum"]
            print(f"{count} processed")
        else:
            i = i + 1

    gdf.to_file(os.path.join(save_dir, get_main_name(shp_file))+'.shp', "ESRI Shapefile")
    print(f"{get_main_name(shp_file)} : done")
    return gdf

def main_multi_process():
    files = GetFileFromThisRootDir(source_dir, '.shp')
    with mp.Pool(num_worker) as pool:
        result = pool.map(process, files)

def main_single_process():
    files = GetFileFromThisRootDir(source_dir, '.shp')
    for file in files:
        process(file)

if __name__ == '__main__':
    main_multi_process()