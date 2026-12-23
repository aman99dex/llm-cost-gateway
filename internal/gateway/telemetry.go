package gateway

import (
	"context"
	"errors"
	"os"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/exporters/otlp/otlpmetric/otlpmetrichttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/propagation"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"
)

const scope = "github.com/aman99dex/llm-cost-gateway"

// StartTelemetry sends traces and metrics to OTEL_EXPORTER_OTLP_ENDPOINT, or only one of
// them if just the ..._TRACES_ENDPOINT or ..._METRICS_ENDPOINT variable is set. Spans carry
// token counts, prices and decisions. They never carry prompts or answers.
func StartTelemetry(ctx context.Context) (stop func(context.Context) error, err error) {
	wanted := func(signal string) bool {
		return os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT") != "" || os.Getenv("OTEL_EXPORTER_OTLP_"+signal+"_ENDPOINT") != ""
	}
	res, err := resource.New(ctx, resource.WithAttributes(attribute.String("service.name", "llm-cost-gateway")), resource.WithFromEnv())
	if err != nil {
		return nil, err
	}
	var stops []func(context.Context) error
	if wanted("TRACES") {
		traces, err := otlptracehttp.New(ctx)
		if err != nil {
			return nil, err
		}
		tp := sdktrace.NewTracerProvider(sdktrace.WithBatcher(traces), sdktrace.WithResource(res))
		otel.SetTracerProvider(tp)
		otel.SetTextMapPropagator(propagation.TraceContext{})
		stops = append(stops, tp.Shutdown)
	}
	if wanted("METRICS") {
		metrics, err := otlpmetrichttp.New(ctx)
		if err != nil {
			return nil, err
		}
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(sdkmetric.NewPeriodicReader(metrics)), sdkmetric.WithResource(res))
		otel.SetMeterProvider(mp)
		stops = append(stops, mp.Shutdown)
	}
	return func(ctx context.Context) error {
		var errs []error
		for _, stop := range stops {
			errs = append(errs, stop(ctx))
		}
		return errors.Join(errs...)
	}, nil
}

type instruments struct {
	tracer             trace.Tracer
	cost, largeCost    metric.Float64Counter
	requests, attempts metric.Int64Counter
}

func newInstruments() (*instruments, error) {
	m := otel.Meter(scope)
	i := &instruments{tracer: otel.Tracer(scope)}
	var errs [4]error
	i.cost, errs[0] = m.Float64Counter("gateway.cost", metric.WithUnit("{USD}"), metric.WithDescription("Paid to providers, failed attempts included"))
	i.largeCost, errs[1] = m.Float64Counter("gateway.cost.all_large", metric.WithUnit("{USD}"), metric.WithDescription("Estimate: the same tokens at the price of the first large model"))
	i.requests, errs[2] = m.Int64Counter("gateway.requests")
	i.attempts, errs[3] = m.Int64Counter("gateway.attempts")
	return i, errors.Join(errs[:]...)
}

func endSpan(span trace.Span, err error) {
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
	}
	span.End()
}
