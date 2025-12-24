"""
策略3：混合式改造 - 最灵活的方案
特点：
1. 支持渐进式迁移：前N个epoch用原LinUCB热启动，后续切换到DualLinUCB
2. 动态模式切换：根据性能指标自动选择最优决策器
3. 状态继承：原LinUCB的历史经验可迁移到DualLinUCB
4. 安全降级：DualLinUCB失败时自动fallback到原LinUCB
"""
import os
import torch
import time
from typing import Dict, Optional, Literal
from compression.infer_compression import CompressionSelector, SharedContext

class HybridRLSelector:
    """
    混合式压缩选择器：智能切换原LinUCB与DualLinUCB
    """
    
    def __init__(self, 
                 compressors: Dict,
                 mode: Literal['original', 'dual', 'auto'] = 'auto',
                 warmup_epochs: int = 5,
                 external_selector: Optional[CompressionSelector] = None,
                 shared_context: Optional[SharedContext] = None,
                 alpha: float = 0.5,
                 lambda_bytes: float = 1e-7):
        """
        参数：
        - mode: 'original'=仅用原LinUCB, 'dual'=仅用DualLinUCB, 'auto'=智能切换
        - warmup_epochs: auto模式下，前N个epoch用原LinUCB预热
        - external_selector: DualLinUCB的CompressionSelector实例
        - shared_context: DualLinUCB的SharedContext实例
        """
        self.compressors = compressors
        self.names = list(compressors.keys())
        self.mode = mode
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        
        # 外部DualLinUCB组件
        self.external_selector = external_selector
        self.shared_context = shared_context
        
        # 原LinUCB参数
        self.alpha = alpha
        self.lambda_bytes = lambda_bytes
        self.param_state = {}  # 原LinUCB状态
        self.last_action = {}
        
        # 性能追踪（用于auto模式决策）
        self.original_rewards = []
        self.dual_rewards = []
        self.active_selector = 'original'  # 当前激活的选择器
    
    def set_epoch(self, epoch: int):
        """设置当前epoch（用于warmup控制）"""
        self.current_epoch = epoch
    
    def _should_use_dual_linucb(self) -> bool:
        """判断是否应使用DualLinUCB"""
        if self.mode == 'original':
            return False
        elif self.mode == 'dual':
            return self.external_selector is not None
        else:  # auto模式
            # 条件1：已完成warmup
            if self.current_epoch < self.warmup_epochs:
                return False
            
            # 条件2：DualLinUCB组件必须可用
            if self.external_selector is None or self.shared_context is None:
                return False
            
            # 条件3：性能对比（如果DualLinUCB表现更好）
            if len(self.dual_rewards) >= 10 and len(self.original_rewards) >= 10:
                dual_avg = sum(self.dual_rewards[-10:]) / 10
                orig_avg = sum(self.original_rewards[-10:]) / 10
                if dual_avg < orig_avg * 0.9:  # DualLinUCB显著更差则回退
                    print(f"⚠️ DualLinUCB性能不佳 ({dual_avg:.3f} < {orig_avg:.3f}), 回退到原LinUCB")
                    return False
            
            return True
    
    def _features(self, grad: torch.Tensor) -> torch.Tensor:
        """原LinUCB的特征提取"""
        numel = grad.numel()
        shape0 = grad.shape[0] if grad.ndim > 0 else 1
        dtype_scale = 1.0 if grad.dtype.is_floating_point else 0.0
        
        with torch.no_grad():
            abs_mean = grad.abs().mean().item()
            abs_max = grad.abs().max().item()
            var = grad.var().item() if grad.numel() > 1 else 0.0
        
        is_cuda = 1.0 if grad.device.type == 'cuda' else 0.0
        elem_size = float(grad.element_size())
        
        return torch.tensor([1.0, float(numel), float(shape0), dtype_scale,
                             abs_mean, abs_max, var, is_cuda, elem_size],
                            dtype=torch.float32)
    
    def _init_param_state(self, param_name: str, dim: int):
        """初始化原LinUCB状态"""
        eye = torch.eye(dim)
        self.param_state[param_name] = {
            'A': [eye.clone() for _ in self.names],
            'b': [torch.zeros(dim) for _ in self.names],
        }
    
    def _select_action_original(self, param_name: str, x: torch.Tensor) -> int:
        """原LinUCB的动作选择"""
        if param_name not in self.param_state:
            self._init_param_state(param_name, x.numel())
        
        A_list = self.param_state[param_name]['A']
        b_list = self.param_state[param_name]['b']
        scores = []
        
        for a_idx in range(len(self.names)):
            A = A_list[a_idx]
            b = b_list[a_idx]
            
            # 稳定的伪逆计算
            A_inv = torch.linalg.pinv(A + 1e-3 * torch.eye(A.shape[0]))
            theta = A_inv @ b
            
            mean = (theta @ x).item()
            ucb = self.alpha * torch.sqrt((x @ (A_inv @ x)).clamp(min=1e-8)).item()
            
            # 对已知稳定compressor的偏好
            comp_name = self.names[a_idx]
            if comp_name in ['topk', 'dgc', 'fp16', 'none']:
                mean += 0.3
            
            scores.append(mean + ucb)
        
        return int(torch.tensor(scores).argmax().item())
    
    def _select_action_dual(self, param_name: str, tensor: torch.Tensor) -> int:
        """DualLinUCB的动作选择"""
        # 更新上下文
        if tensor.numel() > 1:
            with torch.no_grad():
                var = tensor.var().item()
                self.shared_context.data_complexity = min(var / 10.0, 1.0)
        
        # 调用外部选择器
        action_idx, action_params = self.external_selector.select_action(self.shared_context)
        
        # 映射到compressor索引
        comp_type = action_params['type']
        mapping = {
            'fp16': 'fp16',
            'int8': 'dgc',
            '2:4_sparse': 'topk',
            'fp16+2:4_sparse': 'fp16',
            'none': 'none'
        }
        
        comp_name = mapping.get(comp_type, self.names[0])
        if comp_name not in self.names:
            comp_name = self.names[0]
        
        return self.names.index(comp_name)
    
    def _update_original(self, param_name: str, a_idx: int, x: torch.Tensor, reward: float):
        """更新原LinUCB状态"""
        if param_name not in self.param_state:
            return
        
        A_list = self.param_state[param_name]['A']
        b_list = self.param_state[param_name]['b']
        
        # 应用折扣
        gamma = 0.98
        for i in range(len(A_list)):
            A_list[i].mul_(gamma)
            b_list[i].mul_(gamma)
        
        A = A_list[a_idx]
        b = b_list[a_idx]
        A.add_(torch.outer(x, x))
        b.add_(x * float(reward))
        
        self.original_rewards.append(reward)
    
    def compress(self, tensor: torch.Tensor, name: str = None, info=None):
        """
        统一的compress接口，自动路由到合适的选择器
        """
        original_dtype = tensor.dtype
        param_name = name or 'param'
        
        # 提取特征（两种选择器都需要）
        x = self._features(tensor)
        
        # 决策路由
        use_dual = self._should_use_dual_linucb()
        
        try:
            if use_dual:
                a_idx = self._select_action_dual(param_name, tensor)
                self.active_selector = 'dual'
            else:
                a_idx = self._select_action_original(param_name, x)
                self.active_selector = 'original'
        except Exception as e:
            # 异常时fallback到原LinUCB
            print(f"⚠️ 选择器异常: {e}, fallback到原LinUCB")
            a_idx = self._select_action_original(param_name, x)
            self.active_selector = 'original'
        
        comp_name = self.names[a_idx]
        comp = self.compressors[comp_name]
        
        # 执行压缩（带时间测量）
        use_cuda_timer = tensor.is_cuda and torch.cuda.is_available()
        if use_cuda_timer:
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
        else:
            t0 = time.time()
        
        compressed, ctx = comp.compress(tensor, name=param_name, info=info)
        
        if use_cuda_timer:
            end_evt.record()
            end_evt.synchronize()
            total_time = start_evt.elapsed_time(end_evt) / 1000.0
        else:
            total_time = time.time() - t0
        
        # 计算通信字节数
        comm_bytes = 0
        if isinstance(compressed, torch.Tensor):
            comm_bytes = compressed.numel() * compressed.element_size()
        elif isinstance(compressed, (tuple, list)):
            comm_bytes = sum(t.numel() * t.element_size() 
                             for t in compressed if isinstance(t, torch.Tensor))
        
        # 计算奖励
        reward = -total_time - self.lambda_bytes * float(comm_bytes)
        
        # 更新对应的选择器
        if self.active_selector == 'dual' and self.external_selector is not None:
            self.external_selector.update(reward)
            self.dual_rewards.append(reward)
        else:
            self._update_original(param_name, a_idx, x, reward)
        
        # 保存路由信息
        self.last_action[param_name] = (a_idx, ctx)
        routed_ctx = {
            'inner_ctx': ctx,
            'a_idx': a_idx,
            'param_name': param_name,
            'comp_name': comp_name,
            'original_dtype': str(original_dtype),
            'selector_type': self.active_selector
        }
        
        return compressed, routed_ctx
    
    def decompress(self, tensor, ctx):
        """统一的decompress接口"""
        a_idx = ctx.get('a_idx')
        comp_name = self.names[a_idx]
        comp = self.compressors[comp_name]
        
        dtype_str = ctx.get('original_dtype', 'float32').replace('torch.', '')
        original_dtype = getattr(torch, dtype_str)
        
        decompressed = comp.decompress(tensor, ctx.get('inner_ctx'))
        
        if decompressed.dtype != original_dtype:
            decompressed = decompressed.to(original_dtype)
        
        return decompressed
    
    def get_statistics(self) -> Dict:
        """获取性能统计"""
        return {
            'current_epoch': self.current_epoch,
            'active_selector': self.active_selector,
            'original_avg_reward': sum(self.original_rewards[-100:]) / max(len(self.original_rewards[-100:]), 1),
            'dual_avg_reward': sum(self.dual_rewards[-100:]) / max(len(self.dual_rewards[-100:]), 1),
            'original_total_samples': len(self.original_rewards),
            'dual_total_samples': len(self.dual_rewards)
        }
    
    def migrate_state_to_dual(self):
        """
        ⭐ 高级特性：将原LinUCB的历史经验迁移到DualLinUCB
        用于warmup后的平滑过渡
        """
        if self.external_selector is None:
            return
        
        print("[迁移] 开始迁移原LinUCB状态到DualLinUCB...")
        
        # 简化迁移策略：将原LinUCB的reward均值作为DualLinUCB的初始偏置
        if len(self.original_rewards) > 0:
            avg_reward = sum(self.original_rewards) / len(self.original_rewards)
            
            # 为DualLinUCB的所有动作初始化一个乐观的b向量
            for i in range(len(self.external_selector.b)):
                dim = self.external_selector.b[i].shape[0]
                # 注入历史平均奖励
                self.external_selector.b[i] = torch.ones(dim) * avg_reward * 0.5
            
            print(f"[迁移] 已注入历史平均奖励 {avg_reward:.3f} 到DualLinUCB")


# ========== 完整训练集成示例 ==========
def train_with_hybrid_selector():
    """演示如何在训练循环中使用HybridRLSelector"""
    
    # 1. 准备基础compressor
    from base import Compressor
    
    class DummyCompressor(Compressor):
        def compress(self, tensor, name=None, info=None):
            return tensor, {}
        def decompress(self, tensor, ctx):
            return tensor
    
    base_compressors = {
        'fp16': DummyCompressor(),
        'dgc': DummyCompressor(),
        'topk': DummyCompressor(),
        'none': DummyCompressor()
    }
    
    # 2. 初始化DualLinUCB组件（可选，用于dual/auto模式）
    from dual_linucb_infer_compression import CompressionSelector, SharedContext
    
    external_selector = CompressionSelector(alpha=0.5)
    shared_context = SharedContext(
        num_classes=10,
        inter_class_similarity=0.6,
        data_complexity=0.7,
        tensor_cores_util=0.8,
        memory_bandwidth=900.0,
        target_compression_rate=0.5
    )
    
    # 3. 初始化混合选择器
    selector = HybridRLSelector(
        compressors=base_compressors,
        mode='auto',  # ⭐ 智能切换模式
        warmup_epochs=3,  # 前3个epoch用原LinUCB
        external_selector=external_selector,
        shared_context=shared_context,
        alpha=0.5
    )
    
    # 4. 训练循环
    num_epochs = 10
    for epoch in range(num_epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print('='*70)
        
        # 更新epoch（触发warmup逻辑）
        selector.set_epoch(epoch)
        
        # warmup结束时迁移状态
        if epoch == selector.warmup_epochs:
            selector.migrate_state_to_dual()
        
        # 模拟多个batch
        for batch_idx in range(5):
            # 模拟梯度
            gradients = {
                'layer1.weight': torch.randn(64, 3, 7, 7),
                'layer2.bias': torch.randn(64)
            }
            
            # 压缩梯度
            compressed_grads = {}
            contexts = {}
            for name, grad in gradients.items():
                comp_grad, ctx = selector.compress(grad, name=name)
                compressed_grads[name] = comp_grad
                contexts[name] = ctx
            
            # 解压梯度
            decompressed_grads = {}
            for name in compressed_grads:
                decompressed_grads[name] = selector.decompress(
                    compressed_grads[name], contexts[name]
                )
        
        # 输出统计
        stats = selector.get_statistics()
        print(f"\n[统计] Epoch {epoch + 1}:")
        print(f"  激活选择器: {stats['active_selector']}")
        print(f"  原LinUCB平均奖励: {stats['original_avg_reward']:.4f}")
        print(f"  DualLinUCB平均奖励: {stats['dual_avg_reward']:.4f}")
        print(f"  原LinUCB样本数: {stats['original_total_samples']}")
        print(f"  DualLinUCB样本数: {stats['dual_total_samples']}")


if __name__ == "__main__":
    train_with_hybrid_selector()
