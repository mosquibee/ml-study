import jax
import jax.numpy as jnp
from random import randrange

print()

# Read Shakespeare input file into a string
file = open("input.txt", "r", encoding="utf-8")
file_content = file.read()
file.close()

# Build vocabulary from input
vocabulary = sorted(list(set(file_content)))
vocabulary_size = len(vocabulary)
print("Vocabulary size:", vocabulary_size)
print("Vocabulary:", "".join(vocabulary))

# Create encoder/decoder maps
stoi = {}
itos = {}
for i in range(len(vocabulary)):
    stoi[vocabulary[i]] = i
    itos[i] = vocabulary[i]


def encode(text):
    result = []
    for c in text:
        result.append(stoi[c])
    return result


def decode(tokens):
    result = []
    for t in tokens:
        result.append(itos[t])
    return result


# Encode input
tokenised_input = jnp.array(encode(file_content))
print("Input shape:", jnp.shape(tokenised_input))
print("Tokenised input sample:", tokenised_input[:10])

# Split training and validation data
training_data_ratio = 0.9
training_data_length = int(jnp.shape(tokenised_input)[0] * training_data_ratio)
print("Training data length:", training_data_length)
training_data = tokenised_input[:training_data_length]
validation_data = tokenised_input[training_data_length:]

# Split data into blocks and create batch input functions
block_size = 8  # aka context length
first_block = training_data[:block_size+1]
print("First block:", first_block)

block_size = 8  # aka context length, sequence length
batch_size = 4  # how many inputs are processed together in parallel


def get_random_block(data):
    index = randrange(jnp.shape(data)[0] - block_size)
    print("Random index for block:", index)
    return (data[index: (index + block_size)], data[index + 1: (index + block_size + 1)])


def get_random_batch(data):
    xb = []
    yb = []
    for i in range(batch_size):
        x, y = get_random_block(data)
        xb.append(x)
        yb.append(y)
    return {"input": jnp.stack(xb), "target": jnp.stack(yb)}


random_batch = get_random_batch(training_data)
print("A random training batch:")
print("Input:", random_batch["input"])
print("Target (off by one):", random_batch["target"])

# Embedding table will start as
# [1 1 ... 1]
# [2 2 ... 2]
# ...
# [65 65 ... 65]
embedding_table = jnp.matrix_transpose(jnp.broadcast_to(
    jnp.arange(vocabulary_size), [vocabulary_size, vocabulary_size]))
print("Initial embedding_table shape", embedding_table.shape)

def cross_entropy_loss(logits, targets):
    epsilon = 1e-16 # Small value to avoid log(0)
    logits_log = jnp.log(logits)
    print("logits:", logits)
    print("log:", logits_log)


@ jax.jit
def bigram_forward_pass(batched_input, targets):
    logits = embedding_table[batched_input]
    loss = cross_entropy_loss(logits, targets)
    return {"logits": logits, "loss": loss}


# Random batch has shape (B, T), B for batch and T for time
forward_pass_result = bigram_forward_pass(random_batch["input"], [])
# Every single [B, T] element will select one row of the embedding table
# Result will have have (B, T, C), C for channel, which has vocab size
print("Forward pass result shape", forward_pass_result["logits"].shape)

# Resume video at 25min
