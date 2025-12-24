import torch

class Compressor:
    def compress(self, tensor, name=None, info=None):
        raise NotImplementedError

    def decompress(self, tensor, ctx):
        raise NotImplementedError