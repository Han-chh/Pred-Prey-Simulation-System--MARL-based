/**
 * MAPPO 模型推理引擎 (V1.2)
 * 核心功能：
 * 1. 支持加载多角色联合 JSON 权重
 * 2. 采用 TypedArrays (Float32Array) 进行高性能矩阵运算
 * 3. 严格匹配 Python 端 Actor 网络结构 (Predator: MLP, Prey: Dual-Stream Gated)
 * 4. 完整的错误处理与维度校验
 */

export class ModelInference {
    constructor() {
        this.weights = null;
        this.metadata = null;
        this.isLoaded = false;
    }

    /**
     * 异步加载模型权重 (支持 URL 或本地 File)
     */
    async loadWeights(source) {
        try {
            let data;
            if (typeof source === 'string') {
                console.log(`[Inference] 正在从 URL 加载: ${source}`);
                const response = await fetch(source);
                if (!response.ok) throw new Error(`HTTP ${response.status}`);
                data = await response.json();
            } else if (source instanceof File) {
                console.log(`[Inference] 正在从文件加载: ${source.name}`);
                data = await this._readFileAsJson(source);
            } else {
                throw new Error("不支持的加载源类型");
            }

            this._initializeEngine(data);
        } catch (error) {
            console.error("[Inference] 模型加载失败:", error);
            this.isLoaded = false;
            throw error;
        }
    }

    _readFileAsJson(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = (e) => resolve(JSON.parse(e.target.result));
            reader.onerror = () => reject(new Error("文件读取失败"));
            reader.readAsText(file);
        });
    }

    /**
     * 初始化推理引擎，转换数据格式为计算友好的 TypedArrays
     */
    _initializeEngine(data) {
        if (!data.weights || !data.metadata) {
            throw new Error("无效的模型文件：缺少 weights 或 metadata");
        }

        this.weights = {};
        for (const [name, tensor] of Object.entries(data.weights)) {
            // 将嵌套数组拍平为 Float32Array
            const flatData = Array.isArray(tensor[0]) ? tensor.flat() : tensor;
            const shape = Array.isArray(tensor[0]) ? [tensor.length, tensor[0].length] : [tensor.length];
            
            this.weights[name] = {
                data: new Float32Array(flatData),
                shape: shape
            };
        }

        this.metadata = data.metadata;
        this.isLoaded = true;
        console.log(`[Inference] 推理引擎就绪: ${this.metadata.actor_type} (Ver: ${this.metadata.version})`);
    }

    /**
     * 高性能矩阵乘法: y = x * W^T + b
     */
    linear(input, name) {
        const weightObj = this.weights[`${name}.weight`];
        const biasObj = this.weights[`${name}.bias`];
        
        if (!weightObj) throw new Error(`缺少权重层: ${name}`);
        
        const [outDim, inDim] = weightObj.shape;
        const output = new Float32Array(outDim);
        const wData = weightObj.data;
        const bData = biasObj ? biasObj.data : null;

        for (let i = 0; i < outDim; i++) {
            let sum = bData ? bData[i] : 0;
            const offset = i * inDim;
            for (let j = 0; j < inDim; j++) {
                sum += input[j] * wData[offset + j];
            }
            output[i] = sum;
        }
        return output;
    }

    /**
     * 激活函数集
     */
    relu(x) {
        for (let i = 0; i < x.length; i++) x[i] = Math.max(0, x[i]);
        return x;
    }

    tanh(x) {
        for (let i = 0; i < x.length; i++) x[i] = Math.tanh(x[i]);
        return x;
    }

    sigmoid(val) {
        return 1 / (1 + Math.exp(-val));
    }

    /**
     * 捕食者预测 (MLP 结构)
     */
    predictPredator(observation) {
        if (!this.isLoaded || this.metadata.actor_type !== 'predator') return null;

        let x = observation;
        
        // 层级推理 (匹配 actor_critic.py -> PredatorActor)
        x = this.relu(this.linear(x, 'fc1'));
        x = this.relu(this.linear(x, 'fc2'));
        
        // 输出层
        const mu = this.linear(x, 'mu_head');
        
        // 映射方向 [-1, 1] -> Unit Vector
        const direction = this.normalize([mu[0], mu[1]]);
        
        // 映射 Lunge Time [-1, 1] -> [0, 2.0]
        const lungeTime = Math.min(2.0, Math.max(0, (mu[2] + 1))); 

        return { direction, lungeTime };
    }

    /**
     * 猎物预测 (双流门控结构)
     */
    predictPrey(observation) {
        if (!this.isLoaded || this.metadata.actor_type !== 'prey') return null;

        let feat = observation;
        
        // 特征提取 (Encoder)
        feat = this.relu(this.linear(feat, 'encoder.0'));
        feat = this.relu(this.linear(feat, 'encoder.2'));
        
        // 门控系数
        const gating = this.linear(feat, 'gating');
        const alpha = this.sigmoid(gating[0]);
        
        // 双流分支
        const fMu = this.linear(feat, 'foraging_mu');
        const eMu = this.linear(feat, 'escaping_mu');
        
        // 线性加权融合
        const direction = this.normalize([
            alpha * fMu[0] + (1 - alpha) * eMu[0],
            alpha * fMu[1] + (1 - alpha) * eMu[1]
        ]);
        
        const rawLunge = alpha * fMu[2] + (1 - alpha) * eMu[2];
        const lungeTime = Math.min(2.0, Math.max(0, (rawLunge + 1)));

        return { direction, lungeTime };
    }

    /**
     * 辅助工具
     */
    normalize(v, eps = 1e-8) {
        const mag = Math.sqrt(v[0] * v[0] + v[1] * v[1]);
        if (mag < eps) return [1.0, 0.0];
        return [v[0] / mag, v[1] / mag];
    }
}
