# imports
import json
from tinygrad import nn
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import Context, TRAINING
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters, safe_load
from tinygrad.helpers import fetch
from tokenizers import Tokenizer
from pathlib import Path
# ----

# for gpu
# Constants
block_size = 256  # what is the maximum context length for predictions?
batch_size = 64  # how many independent sequences will we process in parallel?
learning_rate = 3e-4  # for optimizer (xnew = xold - lr*grad)
eval_intervals = 500  # how much interval to wait to calc loss
max_iters = 5000  # how many times to update weights
eval_iters = 200  # average 200 batches per split each evaluation
n_embd = 384  # when a token is converted to n_embd dimension vector(vec embedding)
n_head = 6  # number of attention heads running in parallel inside ONE block
n_layer = 6  # number of blocks
dropout = 0.2  # each node gets dropoout probablity of getting dropped
# ------

# for cpu
# Constants
# block_size = 1024  # what is the maximum context length for predictions? batch_size = 64  # how many independent sequences will we process in parallel?
# learning_rate = 1e-3  # for optimizer (xnew = xold - lr*grad)
# eval_intervals = 500  # how much interval to wait to calc loss
# max_iters = 10000  # how many times to update weights
# eval_iters = 200  # average 200 batches per split each evaluation
# n_embd = 768  # when a token is converted to n_embd dimension vector(vec embedding)
# n_head = 12  # number of attention heads running in parallel inside ONE block
# n_layer = 12  # number of blocks
# dropout = 0  # each node gets dropoout probablity of getting dropped
# ------

# # h.<block_number>.<component>.<subcomponent>.<weight/bias>
# with open("model.safetensors", "rb") as f:
#     header_size = int.from_bytes(f.read(8), "little")
#     header = json.loads(f.read(header_size))
#     print(sorted(list(header.keys())))

tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))
vocab_size = tokenizer.get_vocab_size()


def encode(text):
    return tokenizer.encode(text).ids


def decode(ids):
    return tokenizer.decode(ids, skip_special_tokens=False)


"""
architecture:

B: batch size, T: context or block size, C: dimension of a vector (token-> vector); 
so you reprsent a token in a vector form (vec embedding)
input(B,T,C) -> vec embedding + pos embedding -> self-atttention(n times) -> output <- input(B,T,C) (this is called residual network)

In self-atttention:
...-> (key,query,value) -> simple mlp -> (key,query,value) -> simple mlp -> .. ntimes ..

In residual network(ResNet):
you have this structure:
        self-atttention 
        /               \
  input   ----------->  output
        (this is residual)
why do we also connect input to output is because since this is like x = x + f(x)
so we already have a big nn , will have a vanishing gradient problem gradient becomes extremly small large during backprop
and big nn doesnot always imporve perfomannce it might degrade it sometime; 
so to solve this problem by haveing this x = x + f(x) so even if f'(x) -> 0 , you still have x' = 1 so you will have some gradient..
and its also uselful for starting stages because in relu in starting stages (since weight are initlizaed randomly) some will have 0
and they might not be useful so its uselful to have imput to oputp and as the trainin inc the f(x) becomes more important...
and it will be active.


so for attention is for x vector in bth batch, i want it to depend from 1 to x-1 words(in bth batch),
for ex it will depend 10% from word1,1% word2... 6.9% word(x-1) etc
so you can like first have a casual mask matrix W(initializaed at random) and its dim will be .. Col will be T and row will be also T 
(since there are T tokens in a batch size)

W = (T,T) = (8,8) = torch.tril(lower triangular); (ai -> vector embeding of a word)
            a1 a2  a3  a4  a5  a6  a7  a8
      a1  [[1., 0., 0., 0., 0., 0., 0., 0.],
      a2   [1., 1., 0., 0., 0., 0., 0., 0.],
      a3   [1., 1., 1., 0., 0., 0., 0., 0.],
      a4   [1., 1., 1., 1., 0., 0., 0., 0.],
      a5   [1., 1., 1., 1., 1., 0., 0., 0.],
      a6   [1., 1., 1., 1., 1., 1., 0., 0.],
      a7   [1., 1., 1., 1., 1., 1., 1., 0.],
      a8   [1., 1., 1., 1., 1., 1., 1., 1.]])

X: weight matrix (tokens -> vector embedding)
W @ X -> (8,8) @ (2,8,32) -> tensor will multiply with each batch -> (8,8) * (8,32)
so for each token(vector embeding) ai it will be avg of a1 to ai by multiplying W/w.sum(col) @ X -> so you are avging it and one way to modify the W-
in W you can unmask - to float('-inf') first reason is i dont want x token to have influence form future token vectors and
ssec is inseatead of dividing by sum you can apply softmax to W matrix
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.3333, 0.3333, 0.3333, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.2500, 0.2500, 0.2500, 0.2500, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.0000, 0.0000, 0.0000],
        [0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.0000, 0.0000],
        [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.0000],
        [0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250]])

now the thing is each vector/token may not be depenednt upon all the past tokens
so maybe avging over is oversimplfying is and sec reason is suppose a tokens wants 
to ask past tokens that i only want consonents or smthg so its a query...
so each vector(token) will have a query to ask and a key(information to give)
q = X @ wq ; wq -> (C/n_emb ->vector embeddinmg, head_size -> hyperparametere) & ((T,C) * (C,head_size) -> (T,head_size))
k = X @ wk; same
now to check the affinity of which query is the key assoicated with
so you will have a dot product k.q and see which query has high score
and you take that vector embedding (x) or if insteda of x you will define a new
value v = X @ wv where you will take value v (if its affinity/dot product ishigh)


nn.Dropout() is to prevent overfititing when you scale the model, so what it does it that every forward and backward pass
it shuts or zeros down some subset of nodes during training temporary

KV CACHE:


"""

class Head():
    def __init__(self, head_size):
        self.head_size = head_size
        # self.key = nn.Linear(n_embd, head_size)
        # self.query = nn.Linear(n_embd, head_size)
        # self.value = nn.Linear(n_embd, head_size)
        #
        # we will combnine all three in one layer
        self.qkv = nn.Linear(n_embd, 3 * head_size)
        self.k_cache = None
        self.v_cache = None
        self.tril = Tensor.ones(block_size, block_size).tril().is_param_(False)
        self.dropout_p = dropout

    # KV CACHE: each head stores past keys and values for one generation.
    def reset_cache(self):
        self.k_cache = None
        self.v_cache = None

    def __call__(self, x, use_cache=False):
        B, T, C = x.shape  # T is the prompt length, then usually 1.
        q, k, v = self.qkv(x).split(
            self.head_size, dim=-1
        )  # only the calc of new token not old
        past_length = 0
        if use_cache:
            if self.k_cache is not None:
                past_length = self.k_cache.shape[1]
                k = Tensor.cat(self.k_cache, k, dim=1)
                v = Tensor.cat(self.v_cache, v, dim=1)
            self.k_cache, self.v_cache = k, v

        wei = (q @ k.transpose(-2, -1)) * self.head_size**-0.5
        # offset rows by the cached length; include all old + new key columns.
        # so it will select the new token and all the past key
        mask = self.tril[past_length : past_length + T, : past_length + T]
        wei = wei.masked_fill(mask == 0, float("-inf"))
        wei = wei.softmax()
        wei = wei.dropout(self.dropout_p)
        return wei @ v


class MultiHeadAttention():
    """multiple heads in self-atttention in paraller but instead of doing one attention you group it and then add it"""

    def __init__(self, num_heads, head_size):
        # no ModuleList in tinygrad just use simple list
        # when you do get_parameters it will automatically
        # tranverse the lists and find it
        self.heads = [Head(head_size) for _ in range(num_heads)]
        # suppose head1 have some info., head2 have diff info.. so on
        # so after concat all heads(collect all info) thne proj will learn
        # how to mix info from all heads into a useful representaion.
        # its kinda optinal; since FeedForward will do that and can capture
        # non linear relationship
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout_p = dropout

    def __call__(self, x, use_cache=False):
        out = Tensor.cat(*[h(x, use_cache=use_cache) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = out.dropout(self.dropout_p)
        return out


class FeedForward():
    def __init__(self, n_embd):
        # the 4 is a multiple factor define in the paper itself (attention is all you need)
        # to make more compute and make the network wider, the reason its 4 idk? its a hyperparametere
        # you select based on expirement
        # self.net = nn.Sequential(
        #     nn.Linear(n_embd, 4 * n_embd),
        #     # TODO: gpt2 model uses gelu but idk why
        #     # its like x * phi(x); where phi(x) is a probablity being less than x
        #     nn.GELU("tanh"),
        #     nn.Linear(4 * n_embd, n_embd),  # proj matrix
        #     nn.Dropout(dropout),
        # )
        self.linear = nn.Linear(n_embd, 4 * n_embd)
        self.proj = nn.Linear(4 * n_embd, n_embd)  # proj matrix
        self.dropout_p = dropout

    def __call__(self, x):
        h = self.linear(x)
        h = h.gelu(approximate="tanh")
        h = self.proj(h)
        out = h.dropout(self.dropout_p)
        return out


class Block():
    """you will repeat the self-atttention and the mlp multiple times"""

    def __init__(self, n_embd, n_head):
        # n_head = number of attention heads running in parallel inside ONE block
        # head_size = number of features each head outputs
        # Example: n_embd=32, n_head=8 -> head_size=4
        # Concatenating 8 head outputs gives 8*4=32 features
        # Number of stacked blocks is chosen separately
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def __call__(self, x, use_cache=False):
        # you will add layernorm after the sa and forward but there is slight devation since
        # you apply before both.
        x = x + self.sa(self.ln1(x), use_cache=use_cache)
        x = x + self.ffwd(self.ln2(x))
        return x


class BLYAT():
    def __init__(self, vocab_size):
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)# Create a trainable weight matrix
        self.blocks = [Block(n_embd, n_head=n_head) for _ in range(n_layer)] 
        self.ln_f = nn.LayerNorm(n_embd)  # final layernorm
        # after attention it will have language model producing logits
        # in our arch the weights of token_embedding_table and lm_head are same
        # it saves memory and computation as it works both as token embedding
        # and producing logits; and the token embedding works by W[token_id]
        # and mat mul woks in nn.Linear by x.W(T) so it will transpose the matrix
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding_table.weight

    # KV CACHE: clear all layers before a new prompt.
    def reset_cache(self):
        for block in self.blocks:
            for head in block.sa.heads:
                head.reset_cache()

    def cache_length(self):
        cache = self.blocks[0].sa.heads[0].k_cache
        return 0 if cache is None else cache.shape[1]

    def __call__(self, input_idx, target=None, use_cache=False, last_token_only=False):
        B, T = input_idx.shape
        past_length = self.cache_length() if use_cache else 0
        tok_emb = self.token_embedding_table(input_idx)
        pos_emb = self.position_embedding_table(Tensor.arange(past_length, past_length + T))  # (T,C)
        x = tok_emb + pos_emb
        # applying self attention
        # Sequential cannot pass use_cache automatically: forward it to each block.
        for block in self.blocks:
            x = block(x, use_cache=use_cache)
        # applying final layernorm
        x = self.ln_f(x)
        # prodcues logit
        if last_token_only:
            x = x[:, -1:, :]
        logits = self.lm_head(x)  # (B,1,vocab_size)
        B, T, C = logits.shape
        if target is None:
            loss = None
        else:
            logits = logits.reshape(B * T, C)
            target = target.reshape(B * T)
            loss = logits.cross_entropy(target)
        return logits, loss

    @Context(TRAINING=0)
    def generate(self, idx, max_new_tokens, use_cache=True, do_sample=True):
        """Prefill the prompt once, then process only each newly generated token."""
        self.reset_cache()
        try:
            for _ in range(max_new_tokens):
                if use_cache and 0 < self.cache_length() < block_size:
                    idx_cond = idx[:, -1:]  # Decode: only the new token.
                else:
                    # Prefill, or rebuild after the context window slides.
                    # Learned position IDs restart for the cropped window, so
                    # simply dropping the oldest cached K/V would be incorrect.
                    self.reset_cache()
                    idx_cond = idx[:, -block_size:]
                logits, _ = self(idx_cond, use_cache=use_cache, last_token_only=True)
                logits = logits[:, -1, :]
                if do_sample:
                    probs = logits.softmax()
                    idx_next = Tensor.multinomial(probs, num_samples=1)
                else:
                    idx_next = logits.argmax(axis=-1, keepdim=True)
                idx_next = idx_next.realize()
                idx = Tensor.cat(idx, idx_next, dim=1).realize()
            return idx
        finally:
            self.reset_cache()  # Also clear state after an interrupted generation.
