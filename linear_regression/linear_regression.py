print('----------------------- Starting script -----------------------')

# TODO
# - [x] Define linear function
# - [x] Generate training data adding random noise to function
# - [x] Generate testing data
# - [x] Plot graph with all the above
# - [x] Regression:
#   - [x] Start from random params
#   - [x] Calculate loss function (sum of squares)
#   - [x] Use grad to change weights in the direction of derivative
# - [x] Use @jit
# - [x] Inspect HLOs

from time import perf_counter
import jax.numpy as jnp
from jax import grad, random, jit
import matplotlib.pyplot as plt
import matplotlib

# Work around tikinter not finding displays
matplotlib.use('Agg')

# Linear regression function
def linear_regression(w, x):
    return w[0] * x + w[1]

# Actual function that we need to converge to
def actual_linear_function(x):
    return linear_regression([7., 4.], x)

# Generate noisy data points around actual function between [0, 100]
key = random.key(0)
random_between_minus_one_and_one = (random.uniform(key, [100]) - 0.5) * 2
random_width = 80
random_noise = random_between_minus_one_and_one * random_width
x_data = jnp.arange(100.0)
y_actual_data = jnp.fromfunction(actual_linear_function, 100)
y_training_data = y_actual_data + random_noise

@jit
def loss_fn(w):
    y_predicted_data = linear_regression(w, x_data)
    diff = y_training_data- y_predicted_data
    return jnp.sqrt(jnp.sum(jnp.square(diff)))

# Following https://docs.jax.dev/en/latest/aot.html

# traced = loss_fn.trace([2., 4.])
# print(traced.jaxpr)

# { lambda a:f32[100] b:f32[100]; c:f32[] d:f32[]. let
#     e:f32[] = convert_element_type[new_dtype=float32 weak_type=False] c
#     f:f32[100] = mul e a
#     g:f32[] = convert_element_type[new_dtype=float32 weak_type=False] d
#     h:f32[100] = add f g
#     i:f32[100] = sub b h
#     j:f32[100] = square i
#     k:f32[] = reduce_sum[axes=(0,)] j
#     l:f32[] = sqrt k
#   in (l,) }

# lowered = traced.lower()
# print(lowered.as_text())

# module @jit_loss_fn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
#   func.func public @main(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<f32> {jax.result_info = "result"}) {
#     %cst = stablehlo.constant dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00, 7.000000e+00, 8.000000e+00, 9.000000e+00, 1.000000e+01, 1.100000e+01, 1.200000e+01, 1.300000e+01, 1.400000e+01, 1.500000e+01, 1.600000e+01, 1.700000e+01, 1.800000e+01, 1.900000e+01, 2.000000e+01, 2.100000e+01, 2.200000e+01, 2.300000e+01, 2.400000e+01, 2.500000e+01, 2.600000e+01, 2.700000e+01, 2.800000e+01, 2.900000e+01, 3.000000e+01, 3.100000e+01, 3.200000e+01, 3.300000e+01, 3.400000e+01, 3.500000e+01, 3.600000e+01, 3.700000e+01, 3.800000e+01, 3.900000e+01, 4.000000e+01, 4.100000e+01, 4.200000e+01, 4.300000e+01, 4.400000e+01, 4.500000e+01, 4.600000e+01, 4.700000e+01, 4.800000e+01, 4.900000e+01, 5.000000e+01, 5.100000e+01, 5.200000e+01, 5.300000e+01, 5.400000e+01, 5.500000e+01, 5.600000e+01, 5.700000e+01, 5.800000e+01, 5.900000e+01, 6.000000e+01, 6.100000e+01, 6.200000e+01, 6.300000e+01, 6.400000e+01, 6.500000e+01, 6.600000e+01, 6.700000e+01, 6.800000e+01, 6.900000e+01, 7.000000e+01, 7.100000e+01, 7.200000e+01, 7.300000e+01, 7.400000e+01, 7.500000e+01, 7.600000e+01, 7.700000e+01, 7.800000e+01, 7.900000e+01, 8.000000e+01, 8.100000e+01, 8.200000e+01, 8.300000e+01, 8.400000e+01, 8.500000e+01, 8.600000e+01, 8.700000e+01, 8.800000e+01, 8.900000e+01, 9.000000e+01, 9.100000e+01, 9.200000e+01, 9.300000e+01, 9.400000e+01, 9.500000e+01, 9.600000e+01, 9.700000e+01, 9.800000e+01, 9.900000e+01]> : tensor<100xf32>
#     %cst_0 = stablehlo.constant dense<[75.6267242, 87.5727844, -8.83336258, 19.9869537, 43.1821938, -14.519516, 15.6311378, 83.3168869, 99.4826507, 14.3623276, 151.656616, 5.04521942, 110.406693, 105.030533, 165.874207, 1.785260e+02, 169.462433, 159.098602, 131.576508, 61.4243469, 69.038208, 2.242830e+02, 161.011078, 211.754272, 180.358704, 196.816467, 248.908081, 233.798553, 153.862686, 163.695953, 143.907684, 240.030014, 226.677765, 242.215759, 228.0289, 253.497772, 304.520386, 215.896439, 269.0672, 2.674320e+02, 233.443848, 246.824722, 3.188750e+02, 351.530243, 314.724274, 284.078888, 300.28656, 257.178192, 404.949249, 390.94516, 364.277222, 358.777039, 302.664581, 399.491089, 411.649384, 435.280365, 358.101257, 459.086548, 366.666809, 390.378052, 409.752075, 399.263641, 365.605957, 485.043945, 466.390198, 398.038666, 412.296082, 534.494263, 432.015472, 526.249817, 551.158936, 520.804626, 535.06958, 575.699585, 572.877502, 591.282227, 502.783539, 591.653625, 549.491516, 5.861280e+02, 505.393188, 650.341309, 628.104492, 639.428955, 608.114319, 606.955688, 666.45166, 6.252410e+02, 607.882324, 599.992431, 5.741370e+02, 653.531494, 708.596923, 605.595642, 711.769592, 647.461365, 666.704224, 631.877441, 756.347473, 651.827637]> : tensor<100xf32>
#     %0 = stablehlo.convert %arg0 : tensor<f32>
#     %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<100xf32>
#     %2 = stablehlo.multiply %1, %cst : tensor<100xf32>
#     %3 = stablehlo.convert %arg1 : tensor<f32>
#     %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<100xf32>
#     %5 = stablehlo.add %2, %4 : tensor<100xf32>
#     %6 = stablehlo.subtract %cst_0, %5 : tensor<100xf32>
#     %7 = stablehlo.multiply %6, %6 : tensor<100xf32>
#     %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
#     %8 = stablehlo.reduce(%7 init: %cst_1) applies stablehlo.add across dimensions = [0] : (tensor<100xf32>, tensor<f32>) -> tensor<f32>
#     %9 = stablehlo.sqrt %8 : tensor<f32>
#     return %9 : tensor<f32>
#   }
# }

@jit
def stateless_loss_fn(w, x_training_data, y_training_data):
    y_predicted_data = linear_regression(w, x_training_data)
    diff = y_training_data- y_predicted_data
    return jnp.sqrt(jnp.sum(jnp.square(diff)))

# traced = stateless_loss_fn.trace([2., 4.], x_data, y_training_data)
# print(traced.jaxpr)

# { lambda ; a:f32[] b:f32[] c:f32[100] d:f32[100]. let
#     e:f32[] = convert_element_type[new_dtype=float32 weak_type=False] a
#     f:f32[100] = mul e c
#     g:f32[] = convert_element_type[new_dtype=float32 weak_type=False] b
#     h:f32[100] = add f g
#     i:f32[100] = sub d h
#     j:f32[100] = square i
#     k:f32[] = reduce_sum[axes=(0,)] j
#     l:f32[] = sqrt k
#   in (l,) }

# lowered = traced.lower()
# print(lowered.as_text())

# module @jit_stateless_loss_fn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
#   func.func public @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<100xf32>, %arg3: tensor<100xf32>) -> (tensor<f32> {jax.result_info = "result"}) {
#     %0 = stablehlo.convert %arg0 : tensor<f32>
#     %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<100xf32>
#     %2 = stablehlo.multiply %1, %arg2 : tensor<100xf32>
#     %3 = stablehlo.convert %arg1 : tensor<f32>
#     %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<100xf32>
#     %5 = stablehlo.add %2, %4 : tensor<100xf32>
#     %6 = stablehlo.subtract %arg3, %5 : tensor<100xf32>
#     %7 = stablehlo.multiply %6, %6 : tensor<100xf32>
#     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
#     %8 = stablehlo.reduce(%7 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<100xf32>, tensor<f32>) -> tensor<f32>
#     %9 = stablehlo.sqrt %8 : tensor<f32>
#     return %9 : tensor<f32>
#   }
# }
#

# compiled = lowered.compile()
# print(compiled.as_text())

# HloModule jit_stateless_loss_fn, is_scheduled=true, entry_computation_layout={(f32[], f32[], f32[100]{0}, f32[100]{0})->f32[]}, allow_spmd_sharding_propagation_to_parameters={true,true,true,true}, allow_spmd_sharding_propagation_to_output={true}
#
# %region_0.12 (Arg_0.13: f32[], Arg_1.14: f32[]) -> f32[] {
#   %Arg_0.13 = f32[] parameter(0), metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum"}
#   %Arg_1.14 = f32[] parameter(1), metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum"}
#   ROOT %add.15 = f32[] add(%Arg_0.13, %Arg_1.14), metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
# }
#
# %region_0.12.clone (Arg_0.0: f32[], Arg_1.0: f32[]) -> f32[] {
#   %Arg_0.0 = f32[] parameter(0), metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum"}
#   %Arg_1.0 = f32[] parameter(1), metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum"}
#   ROOT %add.0 = f32[] add(%Arg_0.0, %Arg_1.0), metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
# }
#
# %fused_computation (param_0.1: f32[4]) -> f32[] {
#   %param_0.1 = f32[4]{0} parameter(0)
#   %constant.0 = f32[] constant(0)
#   %reduce.1 = f32[] reduce(%param_0.1, %constant.0), dimensions={0}, to_apply=%region_0.12.clone, metadata={op_name="jit(stateless_loss_fn)/jit(main)/reduce_sum" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
#   ROOT %sqrt.0 = f32[] sqrt(%reduce.1), metadata={op_name="jit(stateless_loss_fn)/jit(main)/sqrt" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
# }
#
# %fused_computation.1 (param_0.3: f32[100], param_1.3: f32[], param_2.3: f32[100], param_3.1: f32[]) -> f32[100] {
#   %param_0.3 = f32[100]{0} parameter(0)
#   %param_3.1 = f32[] parameter(3)
#   %broadcast.1 = f32[100]{0} broadcast(%param_3.1), dimensions={}, metadata={op_name="jit(stateless_loss_fn)/jit(main)/mul" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=28}
#   %param_2.3 = f32[100]{0} parameter(2)
#   %multiply.1 = f32[100]{0} multiply(%broadcast.1, %param_2.3), metadata={op_name="jit(stateless_loss_fn)/jit(main)/mul" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=28}
#   %param_1.3 = f32[] parameter(1)
#   %broadcast.0 = f32[100]{0} broadcast(%param_1.3), dimensions={}, metadata={op_name="jit(stateless_loss_fn)/jit(main)/add" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=28}
#   %add.1 = f32[100]{0} add(%multiply.1, %broadcast.0), metadata={op_name="jit(stateless_loss_fn)/jit(main)/add" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=28}
#   %subtract.0 = f32[100]{0} subtract(%param_0.3, %add.1), metadata={op_name="jit(stateless_loss_fn)/jit(main)/sub" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=90}
#   ROOT %multiply.0 = f32[100]{0} multiply(%subtract.0, %subtract.0), metadata={op_name="jit(stateless_loss_fn)/jit(main)/square" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
# }
#
# ENTRY %main.18 (Arg_0.1: f32[], Arg_1.2: f32[], Arg_2.3: f32[100], Arg_3.4: f32[100]) -> f32[] {
#   %Arg_0.1 = f32[] parameter(0), metadata={op_name="w[0]"}
#   %Arg_1.2 = f32[] parameter(1), metadata={op_name="w[1]"}
#   %Arg_2.3 = f32[100]{0} parameter(2), metadata={op_name="x_training_data"}
#   %Arg_3.4 = f32[100]{0} parameter(3), metadata={op_name="y_training_data"}
#   %constant.5 = f32[] constant(0)
#   %subtract_multiply_fusion = f32[100]{0} fusion(%Arg_3.4, %Arg_1.2, %Arg_2.3, %Arg_0.1), kind=kLoop, calls=%fused_computation.1, metadata={op_name="jit(stateless_loss_fn)/jit(main)/square" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
#   %reduce-window = f32[4]{0} reduce-window(%subtract_multiply_fusion, %constant.5), window={size=32 stride=32 pad=14_14}, to_apply=%region_0.12
#   ROOT %reduce_sqrt_fusion = f32[] fusion(%reduce-window), kind=kLoop, calls=%fused_computation, metadata={op_name="jit(stateless_loss_fn)/jit(main)/sqrt" source_file="/home/zero/dev/ml-study/jax-hello-world.py" source_line=91}
# }

stateless_grad_fn = grad(stateless_loss_fn)

# Initial weights
w = jnp.array([3.0, 20.0])
# Save initial line for plotting
y_initial_weights = linear_regression(w, x_data)

print('Ideal loss (based on actual function weights)', stateless_loss_fn([7., 4.], x_data, y_training_data))

# Training params
alpha = 0.0001        # How much to decrease in y axis for loss
num_steps = 100 # Number of training steps on loop
cap = 1    # Cap for delta when updating weights
w0_hist = []    # History of w[0] values
w1_hist = []    # History of w[1] values
loss_hist = []      # History of loss values
max_prints = 10  # Limit number of times to print debug info during training loop

timer_start = perf_counter()
for step in range(num_steps):
    # should_print = step % jnp.floor(num_steps / 10) == 0
    w0_hist.append(w[0])
    w1_hist.append(w[1])
    loss = stateless_loss_fn(w, x_data, y_training_data)
    loss_hist.append(loss)
    # if should_print: print('step', step, ', w', w, ', loss', loss) 

    grad_w = stateless_grad_fn(w, x_data, y_training_data)
    # if should_print: print('grad_w', grad_w) 
    delta = alpha * jnp.array([grad_w[0], grad_w[1]])
    # if should_print: print('delta', delta) 
    capped_delta = jnp.clip(delta, -cap, cap)
    # if should_print: print('capped delta', capped_delta) 
    w = w - capped_delta
timer_stop = perf_counter()

print('Final loss', stateless_loss_fn(w, x_data, y_training_data))
print('Timer diff: ', timer_stop - timer_start) 

# Plot training data and actual, initial and final lines
fig, ax = plt.subplots()
ax.plot(x_data, y_training_data, 'o')
ax.plot(x_data, y_actual_data)
ax.plot(x_data, y_initial_weights)
ax.plot(x_data, linear_regression(w, x_data)) # Final result
plt.savefig('plot.png', format='png')

# Plot history
fig, ax = plt.subplots()
ax.plot(jnp.arange(num_steps), jnp.array(loss_hist))
plt.savefig('hist_loss.png', format='png')
fig, ax = plt.subplots()
ax.plot(jnp.arange(num_steps), jnp.array(w0_hist))
plt.savefig('hist_w0.png', format='png')
fig, ax = plt.subplots()
ax.plot(jnp.arange(num_steps), jnp.array(w1_hist))
plt.savefig('hist_w1.png', format='png')

# Warm-up section:

# print(jnp.array([3, 1]))       # [3 1]
# print(jnp.arange(3))           # [0 1 2]
# print(jnp.zeros(3))            # [0. 0. 0.]
# print(jnp.linspace(3, 3.3, 4)) # [3. 3.1 3.2 3.3]
#
# a = jnp.arange(2)
# print(a.devices())
# print(a.sharding)

# def sq(n):
#     return n[0] * n[0]
#
# d_sq = grad(sq)          # 2x
# a = jnp.array([3.])
# print('a', a)            # [3.]
# print('sq_a', sq(a))     # 9.0
# print('d_sq_a', d_sq(a)) # [6.]

print('------------------------ Ending script ------------------------\n')
