import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
# import sys
# sys.path.append('../../')
from LayerFault import LayerFault
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import bisect
from math import comb
from itertools import islice, combinations
from pybloom_live import BloomFilter

# Code to generate unique faults to inject in the network

# GENERATOR:

class Generator:
    def __init__(self, model, n):
        self.model = model
        self.n = n
        # calcola il numero totale di parametri
        # trova la precisione dei parametri
        # moltiplica il numero per la precisione dei pesi
        total_bits = 0
        # NON SERVE CHE CALCOLO QUESTO OGNI VOLTA PERCHé PERDO TEMPO CON TUTTI STI CICLI, 
        # BASTA AVERE SALVATO ALL'inizio TOT BITS
        self.partitions = []
        self.starts = []
        for name, param in self.model.state_dict().items():
            if name.endswith('.weight'):
                if hasattr(param, 'original_weight_tensor'):
                    param = param.original_weight_tensor.tensor_impl.data.get_plain()[0]
                layer_name = name[:-7]  # Rimuove '.weight'
                dtype = param.dtype
                numel = param.numel()
                if param.is_floating_point():
                    bits = torch.finfo(dtype).bits
                else:
                    bits = torch.iinfo(dtype).bits
                layer_bits = numel * bits
                # print((total_bits, total_bits + layer_bits, param.size(), numel, bits, numel*bits))
                self.partitions.append((total_bits, total_bits + layer_bits, param.size(), numel, bits, numel*bits, layer_name))
                self.starts.append(total_bits)
                total_bits += layer_bits
        
        self.total_bits = total_bits
        
        if self.n > self.total_bits/2:
            self.put_zeros = True
            self.n = self.total_bits - self.n
        else:
            self.put_zeros = False
            
        print(self.put_zeros, total_bits, self.n)

    def partition_positions(self, pos):
        # ripartiziona gli indici random nei layer corrispondenti
        partitioned_pos = [[] for _ in self.starts]
        for value in pos:
            # Trova il primo intervallo dove value < end
            i = bisect.bisect_right(self.starts, value) - 1
            if i >= 0:
                start, end, _, _, _, _, _ = self.partitions[i]
                # print(start, end, value)
                if start <= value < end:
                    partitioned_pos[i].append(value)
        return partitioned_pos
    
    def put_bits(self, partitioned_pos, target_dtype=torch.float32, device='cpu'):
        # ricreare le matrici
        # inserire, in ogni matrice, i bit a 1, 
        # aggiungendo a ogni layer una dimensione, data dalla precisione del peso
        # poi trasforma il layer x precision in layer, schiacciando sulla dimensione della precisione
        layers = []
        for i, (pp, p) in enumerate(zip(partitioned_pos, self.partitions)):
            size, numel, bits, ntimesb, l_name = p[2:]
            if self.put_zeros:
                # print("ZEROS")
                if len(pp) == ntimesb:
                    flat = torch.zeros(numel*bits, dtype=torch.int8, device=device)
                else:
                    flat = torch.ones(numel*bits, dtype=torch.int8, device=device)
                    idxs = np.array(pp) - self.starts[i]
                    flat[idxs] = 0
            else:
                # print("ONES")
                if len(pp) == ntimesb:
                    flat = torch.ones(numel*bits, dtype=torch.int8, device=device)
                else:
                    flat = torch.zeros(numel*bits, dtype=torch.int8, device=device)
                    idxs = np.array(pp) - self.starts[i]
                    flat[idxs] = 1
            flat = flat.view(torch.Size(list(size) + [bits]))
            layer = self.bits_to_dtype(flat, target_dtype)
            # if len(pp)> 0:
            #     print(pp)
            #     if self.put_zeros:
            #         print("ZRS")
            #         mask = np.any(flat.cpu().numpy() != 1, axis=-1)
            #     else:
            #         mask = np.any(flat.cpu().numpy() != 0, axis=-1)
            #     print(np.array2string(flat[mask, :].cpu().numpy(), separator=',', threshold=sys.maxsize), layer[mask])
            #     # print(str(flat[mask, :].cpu().numpy()).replace(" ", ""), layer[mask])
            
            layers.append(LayerFault(i, l_name, layer))
            
        return layers
    
    def bits_to_dtype(self, tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        if not torch.all((tensor == 0) | (tensor == 1)):
            raise ValueError("Tutti i valori devono essere 0 o 1.")

        bit_width = torch.finfo(target_dtype).bits if target_dtype.is_floating_point else torch.iinfo(target_dtype).bits
        byte_width = bit_width // 8

        if tensor.shape[-1] != bit_width:
            raise ValueError(f"L'ultima dimensione deve essere {bit_width} (invece é {tensor.shape[-1]}) per il tipo {target_dtype}")

        orig_shape = tensor.shape[:-1]

        # Raggruppa i bit in byte
        bits = tensor.view(-1, byte_width, 8)

        # Ogni byte da MSB a LSB
        weights = (2 ** torch.arange(7, -1, -1, dtype=torch.uint8)).to(tensor.device)
        bytes_tensor = (bits * weights).sum(dim=-1).to(torch.uint8)  # (N, byte_width)

        # Inverti i byte per ottenere l'interpretazione big-endian
        bytes_tensor = bytes_tensor.flip(-1)  # 🔁 CRUCIAL

        # Interpreta i byte come valori nel tipo target
        flat_bytes = bytes_tensor.contiguous().view(-1)
        result = flat_bytes.view(-1, byte_width).contiguous().view(target_dtype)

        return result.view(*orig_shape)

# RANDOM 1.
# Per generare un fault unico su più layer devo:
# 1. generare N valori (indici) casuali tra 0 a il numero di pesi totali, corrispondenti alla posizione dove inserire il bitflip
# 2. dividere gli indici in vettori corrispondenti ai layer
# 3. convertire gli indici in bit a 1 e trasformarli in matrici con cui fare lo xor

class RandomGenerator(Generator):
    def __init__(self, model, n, seed = 42, capacity = 4_000_000, max=10):
        super().__init__(model, n)
        self.seed = seed

        torch.manual_seed(seed)            # Sets the seed for CPU
        torch.cuda.manual_seed(seed)       # Sets the seed for current GPU
        torch.cuda.manual_seed_all(seed)   # Sets the seed for all GPUs, if you have multiple

        random.seed(seed)                  # Also set Python’s built-in random seed
        np.random.seed(seed)               # And NumPy’s seed for completeness

        # For deterministic behavior (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        self.capacity = capacity
        bloom = BloomFilter(capacity=capacity, error_rate=0.001)
        self.bloom = bloom
        self.max = max
    
    def limited_partition(self, cuts):
        # Step 1: calcola le partizioni iniziali
        
        full_cuts = [0] + cuts + [self.n]
        parts = [b - a for a, b in zip(full_cuts[:-1], full_cuts[1:])]
        # print(parts)
        # Step 2: applica i limiti
        for i in range(len(parts)):
            
            if parts[i] > self.partitions[i][5]:
                excess = parts[i] - self.partitions[i][5]
                parts[i] = self.partitions[i][5]

                # Redistribuisci l'eccesso
                for j in range(len(parts)):
                    if i != j:
                        room = self.partitions[j][5] - parts[j]
                        take = min(excess, room)
                        parts[j] += take
                        excess -= take
                        if excess == 0:
                            break

                if excess > 0:
                    raise ValueError(f"Impossibile distribuire tutto l'excess: {excess} rimasto")
        return parts

    def random_parts(self):
        v = np.zeros(len(self.partitions))
        remaining = self.n
        indices = list(range(len(self.partitions)))
        while remaining > 0 and indices:
            i = np.random.choice(indices)
            max_add = min(self.partitions[i][5] - v[i], remaining)
            if max_add > 0:
                add = np.random.randint(1, max_add + 1)
                v[i] += add
                remaining -= add
            else:
                indices.remove(i)
    
        if remaining > 0:
            # Non è possibile raggiungere la somma n con le soglie date
            raise ValueError("Impossibile creare vettore: la somma delle soglie è minore di n")
        
        return v.astype(int)
    
    # def generate_rand_positions(self, aug = True):
    #     # ritorna un vettore di indici random UNICO
    #     # gli indici rappresentano la posizione del bit 
    #     # => gli indici totali sarranno n° pesi totali * n° bit (precisione peso)
    #     if aug:
    #         if random.random() < 0.5:
    #             parts = self.random_parts()
    #             cnt = 0
    #             while True:
    #                 # print("HI")
    #                 rand_pos = []
    #                 for i, p in enumerate(parts):
    #                     # print(list(range(self.partitions[i][0], self.partitions[i][1])), p)
    #                     if p > 0:
    #                         rand_pos.extend(tuple(sorted(random.sample(range(self.partitions[i][0], self.partitions[i][1]), p))))
    #                 rand_pos = tuple(rand_pos)
    #                 # print(rand_pos)
    #                 if rand_pos not in self.bloom:
    #                     self.bloom.add(rand_pos)
    #                     return rand_pos
    #                 cnt +=1
    #                 if cnt > self.max:
    #                     raise BufferError(f"PIU DI {self.max} TENTATIVI EFFETTUATI E NESSUNA MATRICE TROVATA")
    #     # crea il vettore di indici
    #     # prendi un random sample unico grande N
    #     # print("B")
    #     cnt = 0
    #     while True:
    #         rand_pos = tuple(sorted(random.sample(range(self.total_bits), self.n)))
    #         # print(rand_pos)
    #         if rand_pos not in self.bloom:
    #             self.bloom.add(rand_pos)
    #             return rand_pos
    #         cnt +=1
    #         if cnt > self.max:
    #             raise BufferError(f"PIU DI {self.max} TENTATIVI EFFETTUATI E NESSUNA MATRICE TROVATA")
    
    def generate_rand_positions(self, aug=True):
        attempts = 0
        while attempts < self.max:
            attempts += 1

            if aug and random.random() < 0.5:
                try:
                    parts = self.random_parts()
                except ValueError:
                    # fallback globale se impossibile
                    return self._generate_global()

                rand_pos = []
                deterministic = False

                for i, p in enumerate(parts):
                    lo, hi = self.partitions[i][0], self.partitions[i][1]
                    rng_size = hi - lo
                    if rng_size <= 0:
                        continue
                    if p == rng_size:
                        # unico sample possibile
                        rand_pos.extend(range(lo, hi))
                        deterministic = True
                    elif p > 0:
                        rand_pos.extend(random.sample(range(lo, hi), p))

                rand_pos = tuple(sorted(rand_pos))

                if deterministic and rand_pos in self.bloom:
                    # scarta subito, riprova con un nuovo random_parts
                    continue

                if rand_pos not in self.bloom:
                    self.bloom.add(rand_pos)
                    return rand_pos

            else:
                return self._generate_global()

        raise BufferError("Troppe iterazioni, nessuna matrice trovata")


    def _generate_global(self):
        cnt = 0
        while cnt < self.max * 20:
            cnt += 1
            rand_pos = tuple(sorted(random.sample(range(self.total_bits), self.n)))
            if rand_pos not in self.bloom:
                self.bloom.add(rand_pos)
                return rand_pos
        raise BufferError("Troppi tentativi globali, nessuna matrice trovata")

    
    def generate_bf_layers(self, target_dtype=torch.float32, device='cpu'):
        rand_pos = self.generate_rand_positions()
        partitioned_pos = self.partition_positions(rand_pos)
        layers = self.put_bits(partitioned_pos, target_dtype, device)
        # if len(partitioned_pos[0]) > 3:
        #     print(partitioned_pos[0], layers[0].shape)
        return layers
# RANDOM 2.
# In alternativa si potrebbe 
# 1. generare tutte le generate_element_distributions e 
# 2. ogni volta prenderne una random e 
# 3. iniettare in maniera uniforme N bit per ogni matrice in base all'N indicato dalla generate_elemente_distribution

# EXAUSTIVE
# come stiamo facendo ora =>
# 1. genero le distributions
# 2. in ogni layer inietto una alla volta tutte le combinazioni con N indicato dalla distribution

class ExaustiveGenerator(Generator):
    def __init__(self, model, n, step=1, skip=0):
        super().__init__(model, n) 
        # print(len(self.partitions))
        self.positions, self.total = self.generate_positions()
        self.step = step #int(94587924096/4)
        self.skip = skip
        
    # def generate_positions(self):
    #     return combinations(range(self.total_bits), self.n), comb(self.total_bits, self.n)
    
    # def get_position(self):
    #     try:
    #         # return next(self.positions)
    #         return next(islice(self.positions, self.skip - 1, self.skip))
    #     except StopIteration:
    #         return None

    def generate_positions(self):
        return None, comb(self.total_bits, self.n)

    def get_position(self):
        if self.skip >= self.total:
            raise IndexError
            # return None
        return self.combination_at_index(self.total_bits, self.n, self.skip)

    def combination_at_index(self, n, r, k):
        """Restituisce la k-esima combinazione (0-based) di n elementi presi a r a r."""
        result = []
        a = 0
        for i in range(r):
            while comb(n - a - 1, r - i - 1) <= k:
                k -= comb(n - a - 1, r - i - 1)
                a += 1
            result.append(a)
            a += 1
        self.skip += self.step
        return tuple(result)
    
    def generate_bf_layers(self, target_dtype=torch.float32, device='cpu'):
        pos = self.get_position()
        partitioned_pos = self.partition_positions(pos)
        layers = self.put_bits(partitioned_pos, target_dtype, device)
        return layers
        
    #     self.distributions = self.generate_distributions()
    
    # def generate_distributions(self):
    #     distributions = set()

    #     # Genera tutte le possibili combinazioni di layers che sommano a self.n
    #     for combo in product(range(self.n + 1), repeat=len(self.partitions)):
    #         if sum(combo) == self.n:
    #             distributions.add(tuple(combo))
    #     self.distributions = sorted(distributions)
    #     return self.distributions
        
        

# -----------------------------------------------------------------
# # TESTS:
# import torch
# import random
# import numpy as np


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Dataset e DataLoader
# transform = transforms.ToTensor()
# train_dataset = datasets.MNIST(root='../../multiple_fi/my_net/data', train=True, download=True, transform=transform)
# test_dataset = datasets.MNIST(root='../../multiple_fi/my_net/data', train=False, download=True, transform=transform)

# train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# # Modello
# # model = MnistCNN().to(device)
# # model.load_state_dict(torch.load("../../multiple_fi/my_net/checkpoints/mnist_cnn.pth"))
# # model.eval()

# model = MLP2Hidden(17, 17)
# model = load_quantized_model(model, device, '../../multiple_fi/my_net/h1_17_h2_17/mnist_quantized_model.pth')
# model.to(device)

# # N = int(434944/2) + 1
# N=3
# # N = 434944 - 10
# # # N = 300000
# # rg = RandomGenerator(model, N)

# # for i in tqdm(range(4_000_000)):
# #     layers = rg.generate_random_bf_layers('cuda')
# #     # for l in layers:
# #     #     print(l.shape, l.sum())

# eg = ExaustiveGenerator(model, N)

# # for i in tqdm(range(eg.total)):
# #     layers = eg.generate_exaustive_bf_layers(torch.int8, 'cuda')
# #     # for l in layers:
# #     #     print(l.shape, l.sum())