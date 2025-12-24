import torch
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

def test_minimal_infer():
    """最小化测试INFER"""
    print("开始最小化测试...")
    
    try:
        from compression import CustomIntegratedINFERCompressionSystem
        
        # 使用最小配置
        device = torch.device('cpu')  # 强制使用CPU避免CUDA问题
        print(f"使用设备: {device}")
        
        # 初始化系统
        system = CustomIntegratedINFERCompressionSystem(
            num_classes=10,
            d=100,  # 最小维度
            infer_alpha=0.5,
            compress_alpha=0.5,
            device=device,
            enable_hardware_monitoring=False
        )
        print("✅ 系统初始化成功")
        
        # 创建最小测试数据
        test_data = torch.randn(2, 3, 32, 32, device=device)  # 只用2个样本
        test_labels = torch.tensor([0, 1], device=device)     # 只用2个不同标签
        
        print(f"数据形状: {test_data.shape}, 标签: {test_labels}")
        
        # 测试处理
        result = system.process_batch(test_data, test_labels)
        print("✅ 处理成功完成")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_minimal_infer()
    print(f"\n测试结果: {'成功' if success else '失败'}")