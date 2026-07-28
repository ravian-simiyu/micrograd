#include <vector>
#include <cmath>
#include <functional>
#include <ctime>
#include <memory>

struct Value : public std::enable_shared_from_this<Value>{
	using ValuePtr = std::shared_ptr<Value>;
	double data = 0.0;
	std::vector<ValuePtr> children = {};
	const char* operand = " ";
	const char* label = " ";
	double grad = 0.0;
	std::function<void()> backward = []() {};
	
	Value(double d = 0.0, const char* l = " ")	{
		data = d;
		label = l;
		operand = " ";
		grad = 0.0;
	}

	
	ValuePtr operator*(Value& A) {
		auto result = std::make_shared<Value>();
		result->data = data * A.data;
		result->operand = "*";
		result->children = {shared_from_this() , A.shared_from_this()};

		
		auto self = shared_from_this();
		auto other = A.shared_from_this();
		
		std::weak_ptr<Value> weak_result = result;
		result->backward = [self, other, weak_result]() {
			auto result = weak_result.lock();
			if(!result) return;
			
			(self)->grad += other->data * result->grad;
			(other)->grad += self->data * result->grad;
		};
		return result;
	};
	
	ValuePtr operator+(Value& A) {
		auto result = std::make_shared<Value>();
		result->data = data + A.data;
		result->operand = "+";
		result->children = {shared_from_this() , A.shared_from_this()};

		
		auto self = shared_from_this();
		auto other = A.shared_from_this();
		
		
		std::weak_ptr<Value> weak_result = result;
		result->backward = [self, other, weak_result]() {
			auto result = weak_result.lock();
			if(!result) return;

			(self)->grad += 1.0 * result->grad;
			(other)->grad += 1.0 * result->grad;
		};
		return result;
	};

	ValuePtr operator/(Value& A) {
		auto result = std::make_shared<Value>();
		result->data = data / A.data;
		result->operand = "/";
		result->children = {shared_from_this() , A.shared_from_this()};

		auto self = shared_from_this();
		auto other = A.shared_from_this();
		
		std::weak_ptr<Value> weak_result = result;
		result->backward = [self, other, weak_result]() {
			auto result = weak_result.lock();
			if(!result) return;
			
			(self)->grad += (1.0 / other->data) * result->grad;
			(other)->grad += (-self->data / (other->data * other->data)) * result->grad;
		};
		return result;
	};

	ValuePtr operator-(Value& A) {
		auto result = std::make_shared<Value>();
		result->data = data - A.data;
		result->operand = "-";
		result->children = {shared_from_this() , A.shared_from_this()};

		auto self = shared_from_this();
		auto other = A.shared_from_this();
		
		std::weak_ptr<Value> weak_result = result;
		result->backward = [self, other, weak_result]() {
			auto result = weak_result.lock();
			if(!result) return;
			
			(self)->grad += 1.0 * result->grad;
			(other)->grad += -1.0 * result->grad;
		};
		return result;
	};

	void Backward();
	ValuePtr Tanh(ValuePtr A);
	ValuePtr exp(const Value& A);

	static std::vector<ValuePtr> values(std::initializer_list<double> xs) {
		std::vector<ValuePtr> result;
		result.reserve(xs.size());

		for(double x : xs) {
			result.push_back(std::make_shared<Value>(x));
		}
		return result;
	}
};

Value::ValuePtr operator*(float lhs, Value& rhs) {
	auto c = std::make_shared<Value>(lhs);
	return (*c) * rhs;
}


Value::ValuePtr Tanh(Value::ValuePtr A) {
	auto result = std::make_shared<Value>();
	double x = A->data;
	result->data = (exp(2.0*x) - 1.0)/(exp(2.0*x) + 1.0);
	result->operand = "tanh";
	result->children = {A};

	auto other = A;
		
	std::weak_ptr<Value> weak_result = result;
	result->backward = [other, weak_result]() {
		auto result = weak_result.lock();
		if(!result) return;
		(other)->grad += (1.0 - (result->data * result->data))*result->grad;
	};

	return result;
};

Value::ValuePtr exp(Value& A) {
	auto result = std::make_shared<Value>();
	double x = A.data;
	result->data = exp(x);
	result->operand = "exp";
	result->children = {A.shared_from_this()};

	auto other = A.shared_from_this();
	
	std::weak_ptr<Value> weak_result = result;
	result->backward = [other, weak_result]() {
		auto result = weak_result.lock();
		if(!result) return;

		(other)->grad += ((result->data) * result->grad);
	};

	return result;
}

bool Exists(const Value::ValuePtr v, const std::vector<Value::ValuePtr>& nodes) {
	for(size_t i = 0; i < nodes.size(); ++i) {
		if(nodes[i] == v) {
			return true;
		}
	}
	return false;
}
void BuildTopologicalArrays(const Value::ValuePtr v, std::vector<Value::ValuePtr>& TopologicalArray, std::vector<Value::ValuePtr>& VisitedNodes) {

	if(Exists(v, VisitedNodes)) {
		return;
	}

	VisitedNodes.push_back(v);

	for(size_t i = 0; i < v->children.size(); ++i) {
		BuildTopologicalArrays(v->children[i], TopologicalArray, VisitedNodes);
	}

	TopologicalArray.push_back(v);
}

std::vector<Value::ValuePtr> Build_Topological_Graph(Value& root) {
	std::vector<Value::ValuePtr> TopologicalArray;
	std::vector<Value::ValuePtr> VisitedNodes;

	BuildTopologicalArrays(root.shared_from_this(), TopologicalArray, VisitedNodes);
   	
	return TopologicalArray;
}

void Reverse(std::vector<Value::ValuePtr>& A) {
	int n = A.size();
	for(size_t i = 0; i < (n / 2); i++) {
		Value::ValuePtr tmp = A[i];
		A[i] = A[n - 1 - i];
		A[n - 1 - i] = tmp;
	}
}

void Value::Backward() {
	grad = 1.0;

	std::vector<Value::ValuePtr> TopologicalGraph = Build_Topological_Graph(*this);

	Reverse(TopologicalGraph);
	for(size_t i = 0 ; i < TopologicalGraph.size(); i++) {
		TopologicalGraph[i]->backward();
	}
}

struct Edge {
	Value::ValuePtr From;
	Value::ValuePtr To;
};

double random_uniform(double a, double b) {
	static bool seeded = false;

	if(!seeded) {
		srand(time(NULL));
		seeded = true;
	}
	return a + (b - a) * ((double)rand() / RAND_MAX);
}

struct Parameters {
	std::vector<Value::ValuePtr> params;
};

struct Neuron {
	Value::ValuePtr b;
	std::vector<Value::ValuePtr> weights;

	Neuron(int NoInputs) {
		for(size_t i = 0; i < NoInputs; ++i) {
			weights.push_back(std::make_shared<Value>(random_uniform(-1.0, 1.0)));
		}
		b = std::make_shared<Value>((random_uniform(-1.0, 1.0)));
	}
	
	Value::ValuePtr call(const std::vector<Value::ValuePtr>& xInputs) {
		auto sum = std::make_shared<Value>(0.0);
		//printf("----------------------------------\n");
		//printf("bias = %.4f\n", b->data);

		for(size_t i = 0; i < weights.size(); i++) {
			auto product = (*weights[i]) * (*xInputs[i]);
			sum = (*sum) + (*product);

			//printf("{wi = %.4f, xi = %.4f}\n", weights[i]->data, xInputs[i]->data);
			//printf("sum of (wi * xi) = %.4f\n", sum->data);
		}
		auto activation = (*sum) + (*b);
		//printf("activation of ((wi *xi) + b) = %.4f\n", activation->data);
		auto result = Tanh(activation);
		//printf("Tanh(activation) = %.4f\n", result->data);
		//printf("----------------------------------\n");
		return result;
	}

	Parameters GetNeuronParameters(void) {
		Parameters parameters;
		parameters.params.insert(parameters.params.end(), weights.begin(), weights.end());
		parameters.params.push_back(b);
		return parameters;
	}
	
};

struct Layer {
	std::vector<Neuron> Neurons;

	Layer(int NoInputs, int NoNeurons) {
		for(size_t i = 0; i < NoNeurons; ++i) {
			Neurons.emplace_back(NoInputs);
		}
	}

	std::vector<Value::ValuePtr> call(const std::vector<Value::ValuePtr>& XInputs) {
		std::vector<Value::ValuePtr> outputs;
		for(size_t i = 0; i < Neurons.size(); ++i) {
			outputs.push_back(Neurons[i].call(XInputs));
		}
		return outputs;
	}

	Parameters GetLayerParameters(void) {
		Parameters parameters;
		for(Neuron& neuron: Neurons) {
			Parameters neuronParameters = neuron.GetNeuronParameters();

			parameters.params.insert(parameters.params.end(), neuronParameters.params.begin(), neuronParameters.params.end());
		}
		return parameters;
	}
};
	
struct MultiLayerPerceptron {
	std::vector<Layer> Layers;

	MultiLayerPerceptron(int NoInputs, std::vector<int> NoNeuronsInLayer) {
		NoNeuronsInLayer.insert(NoNeuronsInLayer.begin(), NoInputs);
		for(size_t i = 0; i < NoNeuronsInLayer.size() - 1; ++i) {
			Layers.emplace_back(NoNeuronsInLayer[i], NoNeuronsInLayer[i + 1]);
		}	
	}

	std::vector<Value::ValuePtr> call(const std::vector<Value::ValuePtr>& XInputs) {
		std::vector<Value::ValuePtr> activations = XInputs;
		for(size_t i = 0; i < Layers.size(); ++i) {
			activations = Layers[i].call(activations);
		}
		//printf("----------------------------------\n");
		//printf("Final output = %.4f\n", activations.back()->data);
		//printf("----------------------------------\n");
		return activations;
	}

	Parameters GetMLPParameters(void) {
		Parameters parameters;
		for(Layer& layer: Layers) {
			Parameters layerParameters = layer.GetLayerParameters();

			parameters.params.insert(parameters.params.end(), layerParameters.params.begin(), layerParameters.params.end());
		}
		return parameters;
	}
};
