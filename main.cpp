#include <stdio.h>
#include <stdlib.h>
#include <cstdint>
#include <unistd.h>
#include <sys/wait.h>
#include <cassert>
#include <iostream>

#include <graphviz/cgraph.h>

#include "main.h"

void Build(Value& a, std::vector<Value::ValuePtr>& Nodes, std::vector<Edge>& Edges) {
	
	if(Exists(a.shared_from_this(), Nodes)) {
		return;
	}
	
	Nodes.push_back(a.shared_from_this());
	
	for(int i = 0; i < a.children.size(); ++i) {		
		Edges.emplace_back(Edge{.From = a.children[i], .To = a.shared_from_this()});     
		Build(*a.children[i], Nodes, Edges);
	}
}

struct TraceResult{
	std::vector<Value::ValuePtr> Nodes;
	std::vector<Edge> Edges;
};

TraceResult Trace(Value& a) {
	TraceResult Result;

	Build(a, Result.Nodes, Result.Edges);

	return Result;
}

void DrawDot(TraceResult Result) {
	Agraph_t *g = agopen((char *)"graph", Agdirected, NULL);

	// Declare node attributes
	agattr(g, AGNODE, (char *)"label", (char *)"");
	agattr(g, AGNODE, (char *)"shape", (char *)"ellipse");
	
//	printf("---------------Nodes------------------------------\n");	
	for(int j = 0; j < Result.Nodes.size(); ++j) {
		Value::ValuePtr v= Result.Nodes[j];
		char name[64];
		snprintf(name, sizeof(name), "node_%p", static_cast<void*>(v.get()));
		
		char label[128];
		snprintf(label, sizeof(label), "{data = %.4f | %s | grad = %.4f}",
				v->data,
				v->label,
				v->grad);

		
		Agnode_t *n = agnode(g, name, 1);
		agset(n, (char *)"shape", (char *)"record");
		agset(n, (char *)"label", label);

		Agnode_t *op = NULL;

		if(strcmp(v->operand, " ") != 0) {
			char opName[64];
			snprintf(opName, sizeof(opName), "op_%p", static_cast<void *>(v.get()));
		
			op = agnode(g, opName, 1);
			const char* opLabel = v->operand;
			
			agset(op, (char *)"shape", (char *)"circle");
			agset(op, (char *)"label", opLabel);

			agedge(g, op, n, NULL, 1);
		}
		
		/*printf("%s = {", name);
		printf("%s, ", label);
		printf("%f}\n", v->data);*/
	}
	//printf("---------------Edges------------------------------\n");
	for(int k = 0; k < Result.Edges.size(); ++k) {
		char fromName[64];
		snprintf(fromName, sizeof(fromName), "node_%p", static_cast<void*>(Result.Edges[k].From.get()));

		char toName[64];
		if(strcmp(Result.Edges[k].To->operand, " ") != 0) {
			snprintf(toName, sizeof(toName), "op_%p", static_cast<void*>(Result.Edges[k].To.get()));
		} else {
			snprintf(toName, sizeof(toName), "node_%p", static_cast<void*>(Result.Edges[k].To.get()));
		}

		Agnode_t *from = agnode(g, fromName, 1);
		Agnode_t *to = agnode(g, toName, 1);

		agedge(g, from, to, NULL, 1);
		/*printf("%.2f -> %.2f\n",
			   EdgesArray[k].From->data,
			   EdgesArray[k].To->data);*/
	}	

	FILE *file = fopen("graph.dot", "w");
	agwrite(g, file);
	fclose(file);
	agclose(g);

	pid_t pid = fork();
	if(pid == 0) {
		execlp("dot", "dot", "-Tpng", "graph.dot", "-o", "graph.png", NULL);
		perror("execlp dot");
		_exit(1);
	}
	wait(NULL);
	pid = fork();
	if(pid == 0) {
		execlp("feh", "feh", "graph.png", NULL);
		perror("execlp feh");
		_exit(1);
	}
	wait(&pid);
}

Value::ValuePtr ComputeLoss(std::vector<Value::ValuePtr>& ys, std::vector<Value::ValuePtr>& yPredictions) {
	assert(ys.size() == yPredictions.size());
	// The mean squared error loss-> Performance of the neural net
	std::vector<Value::ValuePtr> losses;
	Value::ValuePtr TotalLoss = std::make_shared<Value>(0.0);
	
	losses.reserve(ys.size());
	
	for(size_t i = 0; i < ys.size(); ++i) {
		auto diff = (*yPredictions[i] - *ys[i]);
		auto loss = (*diff) * (*diff);
		losses.push_back(loss);
		TotalLoss = (*TotalLoss) + (*loss);
	}
	
	//printf("-----------Losses------------------------\n");
	/*for(auto loss : losses) {
		printf("%.4f, ", loss->data);
		}*/
	//printf("\n---------Total-Loss---------------------\n");
	//printf("%.4f", TotalLoss->data);
	
	return TotalLoss;
}

int main(int argc, char* argv[]) {
	if(argc < 2) {
		std::cout << "Usage: Train Model <Iterations>\n";
		return 1;
	}

	int count = std::stoi(argv[1]);
	
	auto xs = {
		Value::values({2.0, 3.0, -1.0}),
		Value::values({3.0, -1.0, 0.5}),
		Value::values({0.5, 1.0, 1.0}),
		Value::values({1.0, 1.0, -1.0}),
	};

	// Targets
	auto ys = Value::values({1.0, -1.0, -1.0, 1.0});

	MultiLayerPerceptron MLP(3, {4, 4, 1});

	Parameters MLPParameters = MLP.GetMLPParameters();

	// Training Loop
	for(int i = 0; i < count; i++) {
		// Predictions
		std::vector<Value::ValuePtr> yPredictions;

		// Forward pass
		for(auto x : xs) {
			auto n = MLP.call(x);
			yPredictions.push_back(n[0]);
		}

		// Compute Loss
		auto TotalLoss = ComputeLoss(ys, yPredictions);

		// BackWard Pass(BackPropagation)
		TotalLoss->Backward();

		// Update Weights and Biases.
		for(auto params : MLPParameters.params) {
			params->data += -0.05 * params->grad;
			params->grad = 0.0;
		}
		printf("Iteration : %d, TotalLoss : %.4f\n", i, TotalLoss->data);
	}
	
	return(0);
}
