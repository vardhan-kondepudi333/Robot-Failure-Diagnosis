"""Ingestion, integrity checks and feature extraction for the Handover Failure Detection dataset.

Partitions stay separate throughout. Trials are identified by ``partition/trialNNNN``
because trial numbers repeat across partitions.
"""

PARTITIONS = ('training', 'val', 'test')
TRAINING_ARCHIVE_NAME = 'training_set.tar.gz'
DATASET_SOURCE = 'https://zenodo.org/records/10708763'
