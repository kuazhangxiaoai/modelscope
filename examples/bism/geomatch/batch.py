from geopandas import GeoDataFrame

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import pandas as pd
import geopandas as gdp
import multiprocessing as mp
import os

addressAField = "address"
addressBField = "ppadress"
num_worker = 4
os.environ["TOKENIZERS_PARALLELISM"] = "false"
shp_file = "/media/yanggang/847C02507C023D84/python_workspace/modelscope/data/refine/schy_0318_all_经济技术开发区.shp"
output_file = "/media/yanggang/847C02507C023D84/python_workspace/modelscope/data/refine_output/bjjj/schy_0318_all_经济技术开发区.shp"

task = Tasks.sentence_similarity
model = '/media/yanggang/847C02507C023D84/python_workspace/modelscope/run/output'
inputs = ('北京市东城区金鱼池中街1号院1号楼1单元622室', '北京市海淀区一号院1号楼')
# v1.2.0和v1.1.2均可尝试使用
pipeline_ins = pipeline(
    task=task, model=model, model_revision='v1.2.0')
results = pipeline_ins(inputs)
print(pipeline_ins(input=inputs))

def match(addressA: str, addressB: str):
    inputs = (addressA, addressB)
    results = pipeline_ins(inputs)
    max_score_index = results['scores'].index(max(results['scores']))
    label = results['labels'][max_score_index]
    result_obj = {"labels": label}
    for score, label in zip(results['scores'], results['labels']):
        result_obj[label] = score
    return result_obj

def postprocess(results: dict):
    new_results = dict(
        scores=results['scores'],
        labels=results["labels"]
    )
    if results["labels"][0] == "not_match" and results['scores'][0] < 0.85:
        results['scores'][0] = 0.0
        new_results["labels"][0] =  results["labels"][1]
        new_results["scores"][0] = results["scores"][1]
        new_results["labels"][1] = results["labels"][2]
        new_results["scores"][1] = results["scores"][2]
        new_results["labels"][2] = results["labels"][3]
        new_results["scores"][2] = results["scores"][3]
        new_results["labels"][3] = "not_match"
        new_results["scores"][3] = 0.0
    return new_results

def process_chunk(chunk:GeoDataFrame):
    for i, row in chunk.iterrows():
        addressA = row[addressAField]
        addressB = row[addressBField]
        if pd.isna(addressA) or addressA == "" or pd.isna(addressB) or addressB == "":
            row["exact"], row["comunity"], row["street"],row['not_match'], row["labels"] = 0.0, 0.0, 0.0, 1.0, "not_match"
            continue
        inputs = (addressA, addressB)
        results = pipeline_ins(inputs)
        results = postprocess(results)
        max_score_index = results['scores'].index(max(results['scores']))
        label = results['labels'][max_score_index]
        result_obj = {"labels": label}
        for score, label in zip(results['scores'], results['labels']):
            result_obj[label] = score
        chunk.loc[i, "exact"] = result_obj["exact_match"]
        chunk.loc[i, "comunity"] = result_obj["comunity_match"]
        chunk.loc[i, "street"] = result_obj["street_match"]
        chunk.loc[i, "not"] = result_obj['not_match']
        chunk.loc[i, "labels"] = result_obj["labels"]
    return chunk

def split(gdf, n=4):
    chunk_size = len(gdf) // n  # 分成4份
    chunks = [gdf.iloc[i:i + chunk_size] for i in range(0, len(gdf), chunk_size)]
    return chunks

def preprocess(gdf:GeoDataFrame):
    gdf["exact"], gdf["comunity"], gdf["street"],gdf["not"], gdf["labels"] = -1.0, -1.0, -1.0, -1.0, ""
    return gdf

def process(shp_file, output_file):
    """
    读取Shapefile文件
    """
    mp.set_start_method("spawn", force=True)
    gdf = gdp.read_file(shp_file)
    gdf = preprocess(gdf)
    chunks = split(gdf, num_worker)
    
    with mp.Pool(num_worker) as pool:
        results = pool.map(process_chunk, chunks)
    result = pd.concat(results)
    result.to_file(output_file, "ESRI Shapefile")

    return

if __name__ == '__main__':
    process(shp_file, output_file)