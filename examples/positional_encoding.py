import os, sys
import mouette as M
import numpy as np
import torch

import implicitlab as IL
from implicitlab.training import TrainingConfig
from implicitlab.training import callbacks

os.makedirs("output", exist_ok=True)
geometry = IL.load_geometry(sys.argv[1])
geometry = IL.data.extract_boundary_polyline_from_2D_mesh(geometry)
print(geometry.geom_type)

DEVICE = IL.utils.get_device()

####### Dataset Sampling

field = IL.fields.Distance(geometry, signed=True, square=False)
sampling_strat = IL.sampling_strategies.CombinedStrategy([
    IL.sampling_strategies.UniformBox(geometry),
    IL.sampling_strategies.NearGeometryGaussian(geometry)
], [2., 1.])

sampler = IL.PointSampler(geometry, sampling_strat, field)
points, val = sampler.sample(2**19)
train_data = IL.data.make_tensor_dataset((points, val))

test_pts, test_val = sampler.sample(2**16)
test_data = IL.data.make_tensor_dataset((test_pts, test_val))

pc = M.mesh.from_arrays(points)
pc.vertices.register_array_as_attribute("val", val)
M.mesh.save(pc, "output/train_pts.geogram_ascii")

###### Training 

# setup model
# enc = IL.nn.encodings.FourierEncoding(geometry.dim, 10)
enc = IL.nn.encodings.RandomFourierEncoding(geometry.dim, 100)
model = torch.nn.Sequential(
    enc,
    IL.nn.MultiLayerPerceptron(enc.output_dim, 128, 5)

).to(DEVICE)

print(f"{IL.nn.count_parameters(model)} parameters")

# Setup trainer
config = TrainingConfig(
    BATCH_SIZE=2**15,
    TEST_BATCH_SIZE = 2**16,
    N_EPOCHS=300,
    LEARNING_RATE=1e-3,
    DEVICE=DEVICE
)

trainer = IL.training.SimpleRegressionTrainer(config)

trainer.add_callbacks(
    callbacks.PrinterCB(),
    callbacks.LoggerCB("output/training_log.txt"),
)
if geometry.dim == 2:
    trainer.add_callbacks(callbacks.Render2DCB("output", 100))
elif geometry.dim == 3:
    trainer.add_callbacks(callbacks.MarchingCubeCB("output", 100))

trainer.set_training_data(train_data)
trainer.set_test_data(test_data)
trainer.train(model)