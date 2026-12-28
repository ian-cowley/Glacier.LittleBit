using Xunit;

namespace Glacier.LittleBit.E2ETests.Harness;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class GpuAndBuildSerialCollection
{
    public const string Name = "GpuAndBuildSerial";
}
