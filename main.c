// Training a simple perceptron in c for AND gate.

#include <stdio.h>
#include <stdint.h>

#define TARGET_SIZE 4

float inputs[4][2] = {
    {0, 0},
    {0, 1},
    {1, 0},
    {1, 1},
};

int targets[4] = {0, 0, 0, 1};

int step_function(float val)
{
    if (val > 0)
    {
        return 1;
    }
    return 0;
}

int activation_function(float *inputs, float *weights, float bias, int length)
{
    float weighted_sum = bias;

    for (int i = 0; i < length; i++)
    {
        weighted_sum += inputs[i] * weights[i];
    }

    return step_function(weighted_sum);
}

void training_loop(float learning_rate, int epochs, int *target, float inputs[4][2], float *weights, float *bias, int length)
{
    for (int e = 0; e < epochs; e++)
    {
        float total_error = 0;

        for (int i = 0; i < TARGET_SIZE; i++)
        {
            int prediction = activation_function(inputs[i], weights, *bias, length);
            int error = target[i] - prediction;
            total_error += error * error;

            if (error == 0)
            {
                continue;
            }

            for (int j = 0; j < length; j++)
            {
                weights[j] += learning_rate * error * inputs[i][j];
            }
            *bias += learning_rate * error;
        }
        printf("Epoch %d, Total Error: %f\n", e, total_error);
        if (total_error == 0)
        {
            break;
        }
    }
}

// A little ascii table representation of the results
void print_table(float *weights, float bias, int length)
{
    printf("--------+------------------+--------+--------\n");
    printf(" Inputs |     Weights      |  Bias  | Output\n");
    printf("--------+------------------+--------+--------\n");
    for (int i = 0; i < TARGET_SIZE; i++)
    {
        int output = activation_function(inputs[i], weights, bias, length);
        printf("  (%d,%d) | [", (int)inputs[i][0], (int)inputs[i][1]);
        for (int j = 0; j < length; j++)
        {
            printf("%6.2f%s", weights[j], (j == length - 1) ? " " : ", ");
        }
        printf("] | %6.2f |   %d\n", bias, output);
    }
}

int main()
{
    float learning_rate = 0.1f;
    int epochs = 100;
    float weights[2] = {0.0f, 0.0f};
    float bias = 0.0f;
    training_loop(learning_rate, epochs, targets, inputs, weights, &bias, 2);
    print_table(weights, bias, 2);
    return 0;
}