import torch
from .base import Compressor

def get_dtype_str(ctx):
    """安全获取数据类型字符串"""
    original_dtype = ctx.get('original_dtype', 'torch.float32')
    if not isinstance(original_dtype, str):
        return str(original_dtype).replace('torch.', '')
    return original_dtype.replace('torch.', '')

class NoneCompressor(Compressor):
    """no-op compression."""
    @staticmethod
    def compress(tensor, name=None, info=None):
        """Returns the tensor unmodified."""
        #return tensor, None
        return  tensor,{'comp_name':'none','original_dtype':tensor.dtype}


    @staticmethod
    def decompress(tensor, ctx):
        """Returns the tensor unmodified."""
        dtype_str = get_dtype_str(ctx)
        return tensor

################################################################################
################################################################################
#实现了一种称为"Deep Gradient Compression的压缩算法。它使用累积的梯度和残差来实现压缩，并通过索引掩码来更新压缩和解压缩过程中的梯度。
class DGCCompressor(Compressor):
    def __init__(self, params):
        self.kp = params['kp']
        self.d = params['d']
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.nclients = 1
        self.momentum = params.get('momentum', 0.9)
        self.gradients = {}
        self.residuals = {}
    
    def update_memory(self, tensor, name):
        # update residuals
        if name in self.residuals:
            mmt = self.residuals[name]
            mmt.mul_(self.momentum).add_(tensor)
        else:
            self.residuals[name] = tensor.detach().clone()
            mmt = self.residuals[name]
        # update accumulated gradient
        if name in self.gradients:
            vec = self.gradients[name]
            vec.add_(mmt)
        else:
            self.gradients[name] = tensor.detach().clone()
            vec = self.gradients[name]
        return vec
    
    def apply_mask(self, name, mask, not_mask):
        self.residuals[name].index_fill_(dim=0, index=mask, value=0)
        self.gradients[name].index_fill_(dim=0, index=mask, value=0)
    
    def compress(self, tensor, name, info=None):
        if tensor.device.type == 'cuda':
            all_start = torch.cuda.Event(enable_timing=True)
            all_end = torch.cuda.Event(enable_timing=True)
            all_start.record()
        else:
            all_start = None
            all_end = None

        orig_size = tensor.size()
        orig_dtype = tensor.dtype
        tensor = tensor.view(-1)
        d = tensor.numel()
        compressed_num = int(self.kp * d)

        if d < compressed_num:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)
            # update residuals and gradients
            tensor = self.update_memory(tensor, name)
            
            # find top values of their indices
            sort, idx = tensor.abs().sort(descending=True)

            res[:compressed_num] = idx[:compressed_num]
            res[compressed_num : 2*compressed_num] = tensor[idx[:compressed_num]]
            mask = idx[:compressed_num]
            not_mask = idx[compressed_num:]
            
            # apply mask
            self.apply_mask(name, mask, not_mask)

        if all_end is not None:
            all_end.record()
            torch.cuda.synchronize()

        overhead = all_start.elapsed_time(all_end) if all_start is not None else 0.0
        # 🔥 关键修复：存储原始形状而不是 size
        return res, {
             'orig_shape': list(orig_size),  # 存储为列表
             'compress_overhead': overhead, 
             'name': name, 
             'comp_name': 'dgc',  # 新增
             'original_dtype': str(orig_dtype) , # 新增
             'd': d,  # 添加原始维度信息
             'compressed_num': compressed_num  # 添加压缩数量信息
        }

    def decompress(self, tensor, ctx):
        ## use the code below to do actually decompression
        if tensor.device.type == 'cuda':
            all_start = torch.cuda.Event(enable_timing=True)
            all_end = torch.cuda.Event(enable_timing=True)
            all_start.record()
        else:
            all_start = None
            all_end = None

        try:
        # 获取原始维度信息并验证
            orig_size = ctx['size']
            d_from_ctx = ctx.get('d', None)
            compressed_num = ctx.get('compressed_num', None)
        
        # 正确计算原始张量元素总数
            expected_d = 1
            for dim_size in orig_size:
              expected_d *= dim_size
            
        # 验证ctx中存储的d是否合理
            if d_from_ctx is not None and d_from_ctx != expected_d:
              print(f"警告：ctx中存储的维度信息不一致，存储值: {d_from_ctx}, 计算值: {expected_d}")
            
        # 使用计算得出的维度
            d = expected_d
        
        # 验证compressed_num是否合理
            if compressed_num is None or compressed_num <= 0:
              compressed_num = int(self.kp * d)
            
        # 防止分配过大的内存
            if d <= 0 or d > 1000000000:  # 限制为10亿个元素以内
              print(f"警告：检测到异常的维度值 d={d}，使用备用方案")
              res = tensor.detach().clone()
              if all_end is not None:
                 all_end.record()
                 torch.cuda.synchronize()
              ctx['decompress_overhead'] = all_start.elapsed_time(all_end) if all_start is not None else 0.0
              dtype_str = get_dtype_str(ctx)
              return res.view(orig_size).to(getattr(torch, dtype_str))

        # 安全处理：确保compressed_num不超过张量长度的一半
            tensor_len = tensor.numel()
        #if tensor_len < 2 * compressed_num:
        #    compressed_num = tensor_len // 2
         # 更严格的边界检查
            if tensor_len < 2 * compressed_num or d <= 0 or compressed_num <= 0:
               res = tensor.detach().clone()
            else:
               res = torch.zeros(size=(d,), device=tensor.device)
           
           
        #if d < 0:
           # res = tensor.detach().clone()
        #else:
          #  res = torch.zeros(size=(d,), device=tensor.device)

            # index_copy_(dim: _int, index: Tensor, source: Tensor) -> Tensor
         #   res.index_copy_(0, (tensor[:compressed_num]).long().clamp(max=d-1), tensor[compressed_num:2*compressed_num])
        #if d <= 0 or compressed_num <= 0:
        #    res = tensor.detach().clone()
        #else:
        #    res = torch.zeros(size=(d,), device=tensor.device)

            # 安全索引操作：确保索引不超过目标张量范围
               indices = tensor[:compressed_num].long()
               values = tensor[compressed_num:2*compressed_num]
            
            # 确保索引在有效范围内
               valid_indices = indices.clamp(max=d-1)
            
            # 移除重复索引以避免冲突
               unique_indices, unique_idx = torch.unique(valid_indices, return_inverse=False, sorted=True)
               if len(unique_indices) > 0:
                # 对应的值也需要调整
                #unique_values = values[unique_idx] if len(unique_idx) == len(values) else values[:len(unique_indices)]
                #res.index_copy_(0, unique_indices, unique_values[:len(unique_indices)])
                #确保值的数量与索引匹配
                   if len(values) >= len(unique_indices):
                     res.index_copy_(0, unique_indices, values[:len(unique_indices)])
                   else:
                # 如果值不够，用可用的值填充
                     res.index_copy_(0, unique_indices[:len(values)], values)
                
            res /= self.nclients        
     
            if all_end is not None:
               all_end.record()
               torch.cuda.synchronize()
            ctx['decompress_overhead'] = all_start.elapsed_time(all_end) if all_start is not None else 0.0
            dtype_str = get_dtype_str(ctx)
            return res.view(ctx['size']).to(getattr(torch, dtype_str))
    
        except Exception as e:
         print(f"解压缩过程中发生错误: {e}")
        # 出现错误时返回原始张量作为后备方案
         if all_end is not None:
            all_end.record()
            torch.cuda.synchronize()
         return tensor.view(ctx.get('size', tensor.shape)).to(tensor.device)

#####################################
################################################################################
#实现了基于Top-K的压缩算法。它选择张量中绝对值最大的K个元素进行压缩，并通过误差反馈（如果启用）来改善压缩质量。
class TopKCompressor(Compressor):
    def __init__(self, params):
        self.kp = params['kp']
        self.ef = params.get('ef', True)
        self.d = params['d']
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.nclients = 1       
        if self.ef:
            self.errors = {}
    
    def compress(self, tensor, name, info=None):
        if tensor.device.type == 'cuda':
            all_start = torch.cuda.Event(enable_timing=True)
            all_end = torch.cuda.Event(enable_timing=True)
            all_start.record()
        else:
            all_start = None
            all_end = None

        orig_size = tensor.size()
        orig_dtype = tensor.dtype
        tensor = tensor.view(-1)
        d = tensor.numel()
        compressed_num = int(self.kp * d)
        
        # 确保compressed_num不超过张量长度
        compressed_num = min(compressed_num, d)
        
        if d < compressed_num:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)

            if self.ef:
                # 如果该张量名称的误差不存在，初始化为零
                if name not in self.errors:
                   self.errors[name] = torch.zeros_like(tensor)
                else:
                  # 检查误差张量和当前张量尺寸是否匹配
                   if self.errors[name].numel() != tensor.numel():
                    # 如果尺寸不匹配，重新创建适当尺寸的误差张量
                      self.errors[name] = torch.zeros_like(tensor)
                self.errors[name] = tensor + self.errors.get(name, 0)
                _, idx = self.errors[name].abs().sort(descending=True)
                res[:compressed_num] = idx[:compressed_num]
                res[compressed_num : 2*compressed_num] = self.errors[name][idx[:compressed_num]]

                self.errors[name][idx[:compressed_num]] = 0

            else:
                _, idx = tensor.abs().sort(descending=True)
                res[:compressed_num] = idx[:compressed_num]
                res[compressed_num : 2*compressed_num] = tensor[idx[:compressed_num]]
        
        if all_end is not None:
            all_end.record()
            torch.cuda.synchronize()

        overhead = all_start.elapsed_time(all_end) if all_start is not None else 0.0
        return res, {
            'size': orig_size, 
            'compress_overhead': overhead, 
            'name': name,
            'comp_name':'topk',
            'original_dtype':str(orig_dtype),
            'd': d,
            'compressed_num': min(compressed_num, d)
        }

    def decompress(self, tensor, ctx):
        ## use the code below to do actually decompression
        if tensor.device.type == 'cuda':
            all_start = torch.cuda.Event(enable_timing=True)
            all_end = torch.cuda.Event(enable_timing=True)
            all_start.record()
        else:
            all_start = None
            all_end = None

        # # Find the number of elements in the original tensor
        #d = 1
        #orig_size = ctx['size']
        d = ctx['d'] if 'd' in ctx else 1
        for width in ctx['size']:
            d *= width
        #compressed_num = int(self.kp * d)
        compressed_num = ctx['compressed_num'] if 'compressed_num' in ctx else int(self.kp * d)
        
        # 安全处理：确保compressed_num不超过张量长度的一半
        tensor_len = tensor.numel()
        if tensor_len < 2 * compressed_num:
            compressed_num = tensor_len // 2
            
        #if d < compressed_num:
         #   res = tensor.detach().clone()
        #else:
          #  res = torch.zeros(size=(d,), device=tensor.device)
        

            # index_copy_(dim: _int, index: Tensor, source: Tensor) -> Tensor
            #res.index_copy_(0, (tensor[:compressed_num]).long().clamp(max=d-1), tensor[compressed_num:2*compressed_num])
        if d <= 0 or compressed_num <= 0:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)

            # 安全索引操作
            indices = tensor[:compressed_num].long()
            values = tensor[compressed_num:2*compressed_num]
            
            # 确保索引在有效范围内
            valid_indices = indices.clamp(max=d-1)
            
            # 移除重复索引以避免冲突
            unique_indices, unique_idx = torch.unique(valid_indices, return_inverse=False, sorted=True)
            if len(unique_indices) > 0:
                # 对应的值也需要调整
                unique_values = values[unique_idx] if len(unique_idx) == len(values) else values[:len(unique_indices)]
                res.index_copy_(0, unique_indices, unique_values[:len(unique_indices)])
        res /= self.nclients        

        if all_end is not None:
            all_end.record()
            torch.cuda.synchronize()
        ctx['decompress_overhead'] = all_start.elapsed_time(all_end) if all_start is not None else 0.0
        dtype_str = get_dtype_str(ctx)
        result = res.view(ctx['size']).to(getattr(torch, dtype_str))
        
        # 如果启用误差反馈机制
        if self.ef:
        # 更新误差反馈
           name = ctx['name']
           if name in self.errors:
            # 检查误差张量和当前张量尺寸是否匹配
              current_error = self.errors[name]
              flattened_tensor = result.view(-1)
              if current_error.numel() == flattened_tensor.numel():
                # 计算并更新误差：原误差减去当前解压缩结果
                  self.errors[name] = current_error - flattened_tensor
              else:
                # 如果尺寸不匹配，重新创建适当尺寸的误差张量
                  self.errors[name] = -flattened_tensor
    
           return result
      

################################################################################
################################################################################
#实现了一种基于随机舍入的压缩算法。它通过随机决定是否保留或舍去每个梯度元素来实现压缩。
class TerngradCompressor(Compressor):
    def __init__(self, params=None):
        self.d = params['d']
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.ef = params.get('ef', True)
        self.nclients = 1

        if self.ef:
            self.errors = {}
    
    def compress(self, tensor, name=None, info=None): 
        orig_size = tensor.size()
        orig_dtype = tensor.dtype
        tensor_max = info["tensor_max"] if info and "tensor_max" in info else tensor.abs().max().item()
        if tensor_max == 0:  # avoid divide by zero
            tensor_max = 1.0
        if tensor.device.type == 'cuda':
            all_start = torch.cuda.Event(enable_timing=True)
            all_end = torch.cuda.Event(enable_timing=True)
            all_start.record()
        else:
            all_start = None
            all_end = None

        if self.ef:
            self.errors[name] = tensor + self.errors.get(name, 0)
            tensor = self.errors[name]

            ### extract max and abs => grad_max is s_t
            tensor_abs = tensor.abs()

            ### randomized rounding
            # each element of b_t indepenently follows the Bernoulli distribution:
            # P(b_tk = 1 | g_t) = |g_tk|/s_t
            # P(b_tk =0 | g_t) = 1 - |g_tk|/s_t
            p = torch.clamp(tensor_abs/tensor_max, 0, 1)
            b = torch.bernoulli(p)

            ### pack coordinates
            res = tensor.sign()*b+1

            self.errors[name] -= tensor_max*(res-1)
        
        else:
            ### extract max and abs => grad_max is s_t
            tensor_abs = tensor.abs()
    
            ### randomized rounding
            # each element of b_t indepenently follows the Bernoulli distribution:
            # P(b_tk = 1 | g_t) = |g_tk|/s_t
            # P(b_tk =0 | g_t) = 1 - |g_tk|/s_t
            p = torch.clamp(tensor_abs/tensor_max, 0, 1)
            b = torch.bernoulli(p)

            ### pack coordinates
            res = tensor.sign()*b+1  
        if all_end is not None:
            all_end.record()
            torch.cuda.synchronize()

        overhead = all_start.elapsed_time(all_end) if all_start is not None else 0.0
        return res, {
             'size': orig_size, 
             'compress_overhead': overhead, 
             'name': name, 
             'scale': tensor_max,
             'comp_name':'Tengrad',
             'original_dtype':str(orig_dtype)
        }

    def decompress(self, tensor, ctx):
        if tensor.device.type == 'cuda':
            all_start = torch.cuda.Event(enable_timing=True)
            all_end = torch.cuda.Event(enable_timing=True)
            all_start.record()
        else:
            all_start = None
            all_end = None  

        # # Find the number of elements in the original tensor
        d = 1
        for width in ctx['size']:
            d *= width
        
        tensor = tensor.float()
        res = (tensor - self.nclients) * ctx['scale'] / self.nclients
        # Note that we are substracting tensor by nclients since we used 0r -11 for 0, and 2 for 1     res = (tensor-self.nclients) * ctx['scale'] / self.nclients

        if all_end is not None:
            all_end.record()
            torch.cuda.synchronize()
        ctx['decompress_overhead'] = all_start.elapsed_time(all_end) if all_start is not None else 0.0

        dtype_str = get_dtype_str(ctx)
        return res.view(ctx['size']).to(getattr(torch, dtype_str))


class FP16Compressor(Compressor):
    """Compress all floating point gradients to 16-bit."""
    def compress(self, tensor, name=None, info=None):
        """Downcasts the tensor to 16-bit"""
        tensor_compressed = tensor
        if tensor.dtype.is_floating_point:
            # Only allow compression from other floating point types
            tensor_compressed = tensor.type(torch.float16)
        #return tensor_compressed, tensor.dtype
        return tensor_compressed, {"comp_name": "fp16", "original_dtype": str(tensor.dtype), "original_shape":tensor.shape}

    def decompress(self, tensor, ctx):
        """Upcasts the tensor to the initialization dtype."""
        dtype_str = get_dtype_str(ctx)
        return tensor.to(getattr(torch, dtype_str))
        #dtype_str = ctx.get('original_dtype', 'torch.float32').replace('torch.', '')
        #return tensor.to(getattr(torch, dtype_str))
        #"""Upcasts the tensor to the initialization dtype."""
        #tensor_decompressed = tensor
        #dtype = ctx
        #if dtype.is_floating_point:
        #    tensor_decompressed = tensor.type(dtype)
       # #return tensor_decompressed
       # return tensor.to(ctx['original_dtype'])


# 为了保持向后兼容，保留原有的DitheringCompressor类
class DitheringCompressor(Compressor):
    """older for original dithering compressor if needed."""
    def __init__(self, params):
        pass
    
    def compress(self, tensor, name=None, info=None):
        return tensor, {
            'comp_name':'dithering',
            'original_dtype':str(tensor.dtype)       
    }

    
    def decompress(self, tensor, ctx):
        dtype_str = get_dtype_str(ctx)
        return tensor.to(getattr(torch, dtype_str))