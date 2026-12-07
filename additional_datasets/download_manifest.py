"""Official download sources verified during Phase 8A research."""
from __future__ import annotations

ZENODO_KUKA = 'https://zenodo.org/records/6461868/files/{name}?download=1'
KUKA_MD5 = {
    'cls-joint-1.csv': ('8e4cbb723f4b25125ef311e7c0564704', 128041914), 'cls-joint-2.csv': ('c846659e304a74f3e79eecba59df8966', 126526851),
    'cls-joint-3.csv': ('6660098766beded0d96fb0fad964e25c', 127912669), 'cls-joint-4.csv': ('3e8d9a0f8f3a42e99058b3f14fbe0737', 128588564),
    'cls-joint-5.csv': ('f09ec7ad382d3216cf5dd704ed07e053', 129796648), 'cls-joint-6.csv': ('22990eba1277baf425311f0802c2ad1e', 128250543),
    'cls-joint-7.csv': ('ed66cc3fef1fd35eb6fb60d171ffde86', 129572496), 'ctc-joint-1.csv': ('de187b890a64de09adbbda53f8dbdfc0', 137105202),
    'ctc-joint-2.csv': ('88461a691f3b2eb1e070abe54632afc4', 135230652), 'ctc-joint-3.csv': ('0bfbfdd354118e2f4d67f55165f8b388', 137127545),
    'ctc-joint-4.csv': ('46be1b372a525cc29c12ad7f47967464', 137042156), 'ctc-joint-5.csv': ('29bab2812f9e1b19f69c0cca1e97dc42', 139676793),
    'ctc-joint-6.csv': ('68514cfe22569b4cce9e93d9162ec154', 137970835), 'ctc-joint-7.csv': ('064b481dc2f17252685a555fdf375537', 140449887),
    'fre-joint-1.csv': ('9387508c41a47e002cf013628e866d61', 260695040), 'fre-joint-2.csv': ('af39fe87936c37e7eeaaa9377ab13c65', 256618433),
    'fre-joint-3.csv': ('98646bc975124079484c7bcfd29a564a', 258733365), 'fre-joint-4.csv': ('5823edefdbb581a032a17865b895e252', 260786304),
    'fre-joint-5.csv': ('623bf162a341fdada5931954eaac8ad7', 263386710), 'fre-joint-6.csv': ('2778da9a92af34795d92dfd11a8b0f9e', 260082453),
    'fre-joint-7.csv': ('0634d3386bc9a2b36fab8e76a8d693a1', 262074614), 'ReadMe.md': ('fcc45128324a41449236c464bddeb5d7', 1539),
}

DOWNLOADS = {
    'additional_dataset_01': [{'name': 'ur3_cobotops.zip', 'url': 'https://archive.ics.uci.edu/static/public/963/ur3+cobotops.zip', 'md5': None, 'size': None}],
    'additional_dataset_02': [{'name': 'voraus-ad-dataset-100hz.parquet', 'url': 'https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet', 'md5': None, 'size': 1115942833}],
    'additional_dataset_03': [{'name': n, 'url': ZENODO_KUKA.format(name=n), 'md5': m, 'size': s} for n, (m, s) in KUKA_MD5.items()],
    'additional_dataset_04': [{'name': 'AURSAD.h5', 'url': 'https://zenodo.org/records/4487073/files/AURSAD.h5?download=1', 'md5': '08e4706cf15144761a12cb86bd071d72', 'size': 6417816949}],
    'additional_dataset_05': [{'name': 'ME-AD.zip', 'url': 'https://zenodo.org/records/20817531/files/ME-AD.zip?download=1', 'md5': 'c74dedb954931034d1870db8cd13e33b', 'size': 10788420015}],
}
