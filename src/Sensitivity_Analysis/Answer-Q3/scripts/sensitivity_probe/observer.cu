// One causal replay per heat, period, observer, phase and gas.
extern "C" __global__ void replay(
    const double *soft, const double *gas, const double *source,
    const double *truth, const unsigned char *scored, const unsigned char *valid,
    const int *length, const double *params, double *loss, double *frames,
    int heats, int periods, int candidates, int width, int return_frames) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= heats * periods * candidates * 8) return;
    int g = lane % 2, ph = (lane / 2) % 4, c = (lane / 8) % candidates;
    int p = (lane / (8 * candidates)) % periods;
    int h = lane / (8 * candidates * periods);
    const double *par = params + ((p * candidates + c) * 2 + g) * 4;
    double first = par[0], second = par[1], eps = par[2];
    bool ou = par[3] != 0;
    double decay = exp(-0.5 / (ou ? first : second)), prior = ou ? second * first / 2 : 0;
    double variance = prior, bias = 0, sum = 0;
    int last = -1, n = 0;
    int base = h * width;
    for (int k = 0; k < length[h]; ++k) {
        int row = base + k;
        bias *= decay;
        if (ou) variance = decay*decay*variance + (1.-decay*decay)*prior;
        if (valid[((h * periods + p) * 4 + ph) * width + k]) {
            double j = source[row];
            int i = int(j);
            double prev = soft[(base+i)*2+g];
            double old = prev + (j-i)*(soft[(base+min(i+1,k))*2+g]-prev);
            double gain;
            if (ou) {
                gain = variance/(1.+variance);
                variance *= 1.-gain;
            } else {
                gain = -expm1(-.5*(k-last)/first);
            }
            bias += gain*(gas[row*2+g]-old-bias);
            last = k;
        }
        double x = soft[row*2+g];
        double scale = eps ? x/(x+eps) : 1.;
        double prediction = fmax(0.,x+scale*bias);
        if (return_frames) frames[lane*width+k] = prediction;
        if (scored[row]) {
            sum += fabs(prediction - truth[row*2+g]);
            ++n;
        }
    }
    loss[lane] = sum / n;
}
