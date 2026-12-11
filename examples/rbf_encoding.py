import implicitlab as IL
from implicitlab.training import callbacks
import os,sys
import mouette as M
import torch


OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
geometry = IL.load_geometry(sys.argv[1])
geometry = IL.data.extract_boundary_polyline_from_2D_mesh(geometry)
print(geometry.geom_type)
DEVICE = IL.utils.get_device()
DOMAIN = M.geometry.AABB([-1.5]*geometry.dim, [1.5]*geometry.dim)


### Hyperparameters
N_LEVELS = 10
R_MAX = 0.5                                       # radius of the coarsest level
R_MIN = 0.01 if geometry.dim==2 else 0.04         # radius of the finest level
TARGET_NEIGHBORS = 24                             # kernels seen by a query wherever a level has centers
LOG2_MAX_CENTERS = 14 if geometry.dim==2 else 18  # log2 of the number of centers per level at most
JITTER = 0.1                                      # perturbation of the grid centers, in cell sizes
FEATURES_PER_LEVEL = 1

# tau is a value times the typical sum of kernel values: TARGET_NEIGHBORS kernels of mean value 1/7 (2D) or 1/14 (3D),
# the mean of the Wendland C2 kernel over the unit ball.
MEAN_WENDLAND = 1/7 if geometry.dim==2 else 1/14
TAU = 0.1 * TARGET_NEIGHBORS * MEAN_WENDLAND

### Training Data
field = IL.fields.Distance(geometry, signed=True, square=False)
sampling_strat = IL.sampling_strategies.CombinedStrategy([
    IL.sampling_strategies.UniformBox(geometry),
    IL.sampling_strategies.NearGeometryGaussian(geometry)
], [1., 1.])
sampler = IL.PointSampler(geometry, sampling_strat, field)
points, val = sampler.sample(2**21, on_ratio=0.1)
train_data = IL.data.make_tensor_dataset((points, val))
test_data = IL.data.make_tensor_dataset(sampler.sample(2**16, on_ratio=0.1))

# Encoding followed by an MLP (hidden width 64, 3 layers) that outputs the signed distance.
enc = IL.nn.encodings.MultiResRBFEncoding(
    geometry, DOMAIN,
    n_levels=N_LEVELS,
    n_features_per_level=FEATURES_PER_LEVEL,
    log2_n_centers_per_level=LOG2_MAX_CENTERS,
    radius_max=R_MAX,
    radius_min=R_MIN,
    normalization_tau=TAU,
    center_jitter_magnitude=JITTER,
    target_mean_number_of_neighbors=TARGET_NEIGHBORS,
)
print(f"Soft normalization: tau = {TAU}")
model = IL.nn.ImplicitSequential(enc, IL.nn.MultiLayerPerceptron(enc.output_dim, 64, 3)).to(DEVICE)
print(f"Parameter count: {IL.nn.count_parameters(model)}")

trainer = IL.training.SimpleRegressionTrainer(IL.training.TrainingConfig(
    BATCH_SIZE = 2**15,
    TEST_BATCH_SIZE = 2**16,
    N_EPOCHS = 100,
    LEARNING_RATE = 1e-3,
    DEVICE = DEVICE,
    OPTIMIZER = "custom",
    COMPILE = True # fixed shapes: the whole model, encoding included, is compiled
))

trainer.optimizer = torch.optim.Adam([
    {"params": model[0].parameters(), "weight_decay": 1e-6}, # as in instant-ngp: no weight decay on the encoding's features
    {"params": model[1].parameters(), "weight_decay": 1e-6},
], trainer.config.LEARNING_RATE, betas=(0.9, 0.99), eps=1e-15)

# Cosine decay of the learning rate down to 1e-8 over the run; print losses, and render (2D) or mesh (3D) at the end.
trainer.add_scheduler(torch.optim.lr_scheduler.CosineAnnealingLR, trainer.config.N_EPOCHS, 1e-8)
trainer.add_callbacks(callbacks.PrinterCB())
if geometry.dim==2:
    trainer.add_callbacks(callbacks.Render2DCB(OUTPUT_DIR, 100))
elif geometry.dim==3:
    trainer.add_callbacks(callbacks.MarchingCubeCB(OUTPUT_DIR, 500, res=512, iso=[0., 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1], full_precision=True))

trainer.set_training_data(train_data)
trainer.set_test_data(test_data)
trainer.train(model)
model.save(os.path.join(OUTPUT_DIR, f"model.inr"))
